"""Library Notes canvas controller.

Controller PR of the Notes extraction series (wave-8 task 2 of
``.superpowers/sdd/2026-09-08-library-decomposition-wave8-notes``; notes
series 2/N; recipe: ``backlog/docs/library-decomposition-recipe.md``;
``library_media_controller.py`` -- the newest and largest prior
single-cluster move -- is the template this mirrors in shape). Owns the
Notes cluster: the database-notes list canvas and its editor/work pane, the
Folder-Files workspace seams the screen owns, the note-import canvas, the
lasting-sync ("Add from files" / sync roots) canvases, the notes footer and
stage/responsive presentation, and the notes focus/scroll restore
machinery. This is the FINAL controller move of the eight-wave Library
decomposition program.

**Cluster derivation.** An ``ast`` census of every ``LibraryScreen``
class-body method whose name contains ``"note"`` (case-insensitive), run
fresh at this task's own execution time (the recipe's "never trust a
carried-over count" rule, SS6): **291 raw ``FunctionDef`` matches, 285
unique names**. The 6-name gap is NOT a property/setter pair, as in every
prior series -- it is a **byte-identical DUPLICATE block dev shipped twice**
(see the duplicate-block paragraph below). Of the 285, 93 carry an ``@on``
decorator, 6 are ``action_*``, 7 are ``@staticmethod``, 5 are ``@property``,
and **0 are ``@work``**.

**Recipe SS4's third whitelist member -- ``on_<message>`` NAME-dispatched
handlers -- is INERT for notes, and this is the first series to resolve it
rather than assume it.** The wave-8 plan predicted the opposite ("notes
likely OWNS name-dispatched handlers... the census must enumerate them
explicitly and the prune whitelist must be exercised with evidence"), and
task 1's own hand-off repeated the prediction. Both are wrong, and the
evidence is mechanical: the 93 ``@on``-decorated notes handlers split **63
selector-bound decorators / 36 Message-typed decorators (35 unique method
names**, because ``handle_library_notes_lasting_back`` carries two). Every
one of those 36 Message classes was imported and its ``handler_name``
READ -- ``LibraryNoteImportCanvas.ImportRequested`` computes
``on_library_note_import_canvas_import_requested``,
``LibraryNoteWorkPane.EditorReady`` computes
``on_library_note_work_pane_editor_ready``, and so on -- and **not one
matches the name of the method decorated with it**. Run the other way, over
every ``Message`` subclass in ``Widgets/Library`` (113 distinct
``handler_name``s), the only ones that ARE ``LibraryScreen`` methods are 4
Textual builtins (``on_resize``, ``on_key``, ``on_mouse_down``,
``on_descendant_focus``) and the 7 prompts-owned
``on_prompt_block_editor_*``. ``LibraryScreen`` carries **17** ``on_*``
methods in total: 10 lifecycle hooks and those 7. Zero are notes-owned.
``test_no_notes_handler_is_name_dispatched_by_textual`` pins both directions
so a later notes widget that DOES introduce a name-dispatched handler fails
loudly instead of being pruned silently.

Two completeness checks ran alongside the census:

- a decorator scan for any NON-notes-named method carrying a
  ``#library-note*``/``.library-note*``/``*Note*`` ``@on`` selector: **one
  hit, a false positive** -- ``set_library_collection_capture_mode``'s
  four-selector list includes ``#library-collections-mode-notes``, a
  Collections button;
- a reverse call-graph fixpoint for NON-notes-named methods whose every
  in-class caller is (transitively) notes-named -- the "bare-named cluster
  member" shape the conversations exemplar's own ``_conversation_records``
  miss made the recipe warn about. It returns **6 names**, every one
  SHELL-named and none moved: ``_apply_library_emergency_geometry`` with its
  two helpers ``_capture_library_emergency_restore_receipt`` and
  ``_restore_library_emergency_receipt`` (the emergency-geometry family),
  ``_library_compose_scoped_ref``, ``_library_landing_control_row_id`` and
  ``_library_landing_focus_control_id`` (landing/compose shell helpers).
  Each is a general shell primitive that happens to have only one live
  caller today; moving them would relocate shell infrastructure into a
  subsystem controller, which is the One Home Rule violation the media
  series' review-set ruling refused at the same shape. The one a mover calls
  (``_apply_library_emergency_geometry``, from
  ``_apply_library_notes_stage_legs``) is bound as a named late-binding
  dependency instead.

**The duplicate block, disclosed rather than tidied away.** Six notes
methods were defined TWICE on ``LibraryScreen`` at the parent
(``2641ff0a0``): ``_library_notes_work_session_reader_width``,
``_dispatch_library_notes_work_session``,
``_library_notes_work_first_preferences``, ``_set_library_notes_source``,
``_dispatch_database_note_identity_cleared`` and
``_activate_database_note_work_session``, at ``library_screen.py``
``:6557-6662`` and ``:6663-6768``. The two 106-line blocks are **byte-for-byte
identical** (verified by string comparison, not by eye), so the second
definition silently won at class creation and behaviour never depended on
which. It is a dev-side merge artefact, not this program's: ``git log -L``
attributes the first block to ``7cf89de6c`` ("consolidate long-lived branch
changes") and the second to ``fd505637f`` ("apply work-first Notes
sessions"). A move cannot preserve it -- two delegators cannot share one
name -- so **both copies are removed and ONE delegator per name is
installed**; the definition that lands on this controller is byte-identical
to both. That is why this commit removes 4,034 source lines from the screen
for 3,934 lines of controller body: the 100-line difference is the duplicate
block plus its own blank lines, and it is stated here so a reviewer reading
the two numbers does not have to reconstruct why they differ.

**Single vs. split controller: SINGLE, decided by connected components, not
by feel.** The decision was taken at the point the split had to be made --
over the **196-name candidate MOVE set as it stood then**, before the later
hazard classes (2/3's ``LibraryScreen.<x>(self)`` family and everything after
it) trimmed it to 185. Building the ``self.<name>`` reference graph over
those 196 yields **one connected component of 135 names, one of 9 (the
note-import canvas handlers), one of 2, and 50 isolated singletons**
(135+9+2+50 = 196); adding an edge between any two of them that touch the
same ``LibraryNotesState`` field collapses that to **one component of 154
plus one of 9, one of 2 and 31 singletons** (154+9+2+31 = 196).

**Re-derived over the FINAL 185 movers with the identical instrument** (a
``self.<attr>`` walk PLUS the ``getattr(self, "<literal>")`` spelling, since
that is the same spelling the binding census has to honour): **126 + 9 + 2 +
48 singletons**, and **146 + 9 + 2 + 28** once shared-field edges are added.
An independent re-derivation that counts only plain ``self.<attr>`` edges,
without the literal-``getattr`` spelling, measures **142 + 9 + 3 + 2 + 29**;
both are recorded because the difference is entirely that one spelling, and
both say the same thing about the seam. **The verdict is unaffected by which
set or which instrument is used** -- every profile is one dominant component,
the same 9-member note-import group, one 2-member pair, and singletons. The
only candidate seam of any size is that 9-member
note-import group -- but four of the five ``LibraryNoteImportCanvas``
handlers outside it (``...add_source``, ``...cancel``, ``...collision_name``,
``...page``) are singletons only because they touch nothing else, and every
one of the nine reaches the same ``_library_note_import_controller`` WIRING
instance and the same ``_library_note_import_*`` state fields, so splitting
them out would produce a second controller of ~13 methods sharing a wiring
handle and a state object with the first. That buys nothing the ratchet's
per-file governance (SS17) does not already give. The feared size did not
materialise either: the hazard exclusions below remove 100 of the 285
candidates, so the 185 that move carry **3,934 source lines** of body,
putting this file within a few hundred lines of
``library_media_controller.py``'s 4,630.

**100 of the 285 candidates excluded, not moved (185 move).** Counted as
DISJOINT classes, in the order applied, so the numbers sum. Classes 1-9
come from the static censuses; class 10 came from this task's own battery,
which recipe SS3 records as the EXPECTED shape of the work rather than a
smell ("a battery-found hazard shrinking the mover set legitimately amends
the RED tuple"):

1. **57 unbound-fake-self test-bypass exclusions** (recipe SS3's first
   documented shape). Found by an ``ast`` census over ALL of ``Tests/``
   (3,372 files; never a ``-k``-filtered subset, per the seventh shape's
   filter-blindness rule) for every reference to
   ``LibraryScreen.<cluster-name>`` -- as a direct
   ``LibraryScreen.<name>(fake, ...)`` call, as a
   ``types.MethodType(LibraryScreen.<name>, fake)`` binding, and as
   ``getattr(LibraryScreen, "<name>")`` with a quoted-string name (the
   spelling SS3 requires every census to search for independently of the call
   that consumes it). The population concentrates in the notes tree/folder
   navigator suites -- ``_execute_library_notes_tree_mutation`` alone has 14
   sites, ``_load_library_notes_tree_slice`` 11,
   ``_reconcile_library_notes_tree_mutation`` 11. All 57 stay on
   ``LibraryScreen``, UNMOVED, full-bodied -- the recipe's established
   accommodation.

2. **11 further in-file ``LibraryScreen.<name>(self, ...)`` TARGETS -- a
   shape no prior series in this program has had to exclude.** Twenty
   notes methods are called, from inside ``library_screen.py`` itself, as
   an UNBOUND class call with ``self`` passed explicitly
   (``LibraryScreen._sync_library_notes_tree_canvas_if_present(self)``, 11
   sites; ``LibraryScreen._load_library_notes_tree_slice(self, ...)``, 7;
   ``LibraryScreen._supersede_library_notes_navigation(self)``, 6; and 17
   more targets). Nine were already excluded under class 1; these 11 are
   the remainder. The shape is written that way precisely BECAUSE those
   methods are unit-tested against ``SimpleNamespace`` fakes, and it is
   undeferrable: if such a target became a one-line delegator, the call
   ``LibraryScreen._target(self)`` would run the delegator body with a
   ``self`` that is whatever object the caller handed it, reaching for a
   ``_notes_controller`` attribute that object does not have.

3. **8 further CALLERS of that same shape.** Twenty-four candidates spell an
   unbound ``LibraryScreen.<x>(self, ...)`` call in their own body; 16 were
   already excluded above, and these 8 are the remainder
   (``_begin_library_note_create``, ``_create_library_note``,
   ``_delete_library_note_claimed``, ``_discard_new_library_note``,
   ``_invalidate_library_notes_tree_for_unmount``,
   ``_request_library_notes_tree_initial_load``,
   ``_schedule_library_notes_tree_mutation``,
   ``handle_library_note_delete_confirm``). Moved, their ``self`` would be
   the CONTROLLER, and the screen-resident target would then run against an
   object that is not the screen -- the same class of silent identity
   substitution recipe SS3's sixth bypass shape records, one indirection out.
   Excluding caller and target together keeps the whole unbound-call family
   in one place.

4. **8 further instance-attribute-monkeypatch exclusions** (recipe SS3's
   second shape), on top of the 5 the classes above already cover. Each is
   patched on a REAL, ``__init__``-constructed ``LibraryScreen`` -- the
   receiver of every candidate site was resolved to its binding statement
   rather than assumed, which matters here because this cluster's tests use
   the identifier ``screen`` for both real screens and ``SimpleNamespace``
   fakes (``test_library_notes_rename_propagation_t31796.py``'s
   ``_wiring_screen`` and ``test_library_notes_reader.py``'s ``tree_screen``
   are fakes; ``test_library_inspection_admission.py``'s
   ``library``-fixture ``screen`` and ``test_library_shell.py``'s
   ``_active_library_screen(host)`` are real). The 13 real-screen names are
   ``_acquire_file_notes_transition``,
   ``_apply_library_notes_stage_visibility``, ``_arm_library_note_editor``,
   ``_capture_library_notes_focus_identity``, ``_flush_active_file_notes``,
   ``_flush_library_note_save``, ``_focus_library_notes_tree_after_page``,
   ``_push_library_note_import_picker``, ``_save_library_note``,
   ``_schedule_library_note_autosave``,
   ``_sync_library_notes_tree_canvas_if_present``,
   ``_transition_library_notes_presentation`` and
   ``refresh_notes_sync_runtime``. The governing rule is recipe SS3's
   OPENING one, not a narrower dependency test: a name a test patches on a
   real ``LibraryScreen`` keeps its whole in-cluster call graph
   screen-routed until that subsystem's cleanup PR retargets the fixtures.
   Under a mover-caller map re-derived at the parent tree, **6 of the 13 do
   have a direct MOVER calling them as ``self.<name>(...)``**
   (``_apply_library_notes_stage_visibility``, ``_arm_library_note_editor``,
   ``_capture_library_notes_focus_identity``, ``_flush_library_note_save``,
   ``_save_library_note``, ``_schedule_library_note_autosave``), so for
   those the patch is directly bypassable by a moved body; the other 7 are
   held by the conservative rule rather than by a demonstrated bypass. Both
   halves are stated, per SS3's own "an exclusion's justification is a claim"
   rule.

5. **5 not-notes-owned exclusions** -- substring false positives of the
   ``"note"`` census, each owned by another subsystem by name and by
   caller: ``_resolve_library_export_chachanotes_db`` (Export; the DB name
   ``chachanotes`` contains the substring) and the four Collections
   quick-capture methods ``link_library_collection_capture_note``,
   ``retain_library_collection_quick_capture_note``,
   ``save_library_collection_capture_note`` and
   ``unlink_library_collection_capture_note``, all four of which
   ``Tests/Architecture/test_library_collections_wiring.py`` already pins by
   name as Collections cluster members.

6. **4 further members of the ``_library_note_session`` projection-property
   family.** ``LibraryScreen`` carries exactly five ``@property`` members in
   this cluster, defined as one contiguous block at ``library_screen.py``
   ``:3944-3985``: ``_library_note_detail``, ``_library_note_version``,
   ``_library_note_dirty``, ``_library_note_conflict_snapshot`` and
   ``_library_note_preview_snapshot``. Every body is a 4-to-15-line
   read-only projection of ``self._library_note_session.snapshot`` -- the
   WIRING coordinator instance task 1 deliberately kept OFF
   ``LibraryNotesState``. ``_library_note_dirty`` is independently excluded
   as a class-monkeypatch (class 7), so moving the other four would split a
   five-member family across two homes for no gain -- the One Home Rule
   ruling the media series applied to its own review-set family. Movers that
   read ``_library_note_dirty``/``_library_note_version`` get getter-only
   accessors, exactly as any other shared shell read.

7. **3 shared-shell-helper exclusions, by the >=2-subsystems rule applied to
   a METHOD rather than a field** -- the ``_sanitize_media_field``
   precedent, three times over. ``_sanitize_note_content`` is called by
   ``_run_library_prompts_import`` and ``_stage_library_prompt_for_console``
   and is bound by BOTH ``library_prompts_controller.py`` and
   ``library_skills_controller.py``; ``_library_note_keywords_from_input``
   is called by ``_write_library_prompt_export_file`` and is bound by
   ``library_prompts_controller.py``;
   ``_sync_library_notes_reader_layout_from_shell`` is called by the
   multi-subsystem pane dispatcher ``_toggle_library_media_reader_pane``, is
   bound by ``library_media_controller.py``, and is called by the shared
   ``_sync_library_canvas`` dispatcher off the bare ``self`` this cluster's
   own movers hand it. All three stay on the screen; this controller binds
   them the same way its siblings do.

8. **1 further class-monkeypatch exclusion** (recipe SS3's opening rule).
   ``_library_note_dirty`` (``monkeypatch.setattr(LibraryScreen, ...)`` at
   ``test_library_shell.py:2419`` and ``monkeypatch.setattr(type(screen),
   "_library_note_dirty", property(...))`` at ``:17652-17656``) is the only one of the three class-patched names
   (``_focus_library_notes_tree_after_page``,
   ``_refresh_library_note_detail``) not already covered above.
   ``_refresh_library_note_detail`` is additionally one of the FOUR names
   recipe SS3 records as permanently screen-routed shared shell
   infrastructure.

9. **1 module-globals-coupling exclusion** (recipe SS3's oldest shape,
   restated as the eighth numbered shape's mechanical census). The census
   ran to completion: all **82 bare module-global names** the 185 mover
   bodies read, crossed against every ``library_screen``-scoped patch shape
   (direct-attribute, fully-qualified string, two-argument
   ``monkeypatch.setattr``/``patch.object``) across ALL of ``Tests/``, under
   every alias tests actually import the module as -- ``library_screen``,
   ``library_screen_module``, ``library_module``, ``screen_module``, the
   list DERIVED by ``ast`` rather than assumed, per wave-5 task 3's own
   lesson. 10 names had hits; each hitting test was read:

   - ``validate_path_simple`` -> **ACTIVE** (3 sites, 2 files).
     ``test_library_shell.py::test_library_shell_note_write_export_file_
     rejects_invalid_path`` patches ``library_screen_module.
     validate_path_simple`` with a raising stub, then calls
     ``screen._write_library_note_export_file(...)`` on a REAL screen and
     asserts the destination file was NOT written and a warning fired.
     Moved, the body's bare name would resolve through THIS module's
     ``__globals__``, the real validator would accept the ``tmp_path``
     destination, and the file would be written.
     ``_write_library_note_export_file`` excluded; its one mover caller
     reaches it through a named late-binding dependency.
   - ``_sync_library_canvas`` -> **LATENT, kept** (33 sites across 10
     files; "site" per the ingest controller's own definition -- one match,
     one line, of the 3-shape pattern set, deduplicated by line number
     within a file). 31 call sites in 26 movers pass bare ``self`` here.
     Every one of the 33 sites was mapped to its enclosing test function;
     none patches the dispatcher in a way a notes mover's own call path
     observes. Same systemic shape and same verdict every sibling
     controller already carries.
   - ``_LibraryNotesRestoreGuard`` (3 sites), ``LIBRARY_ROW_BROWSE_NOTES``
     (2), ``LIBRARY_NOTES_SOURCE_DATABASE``, ``LIBRARY_NOTES_SOURCE_FILES``,
     ``NoteFlushOutcomeKind``, ``build_library_shell_state``,
     ``resolve_adaptive_reader_layout``, ``asyncio`` -> **LATENT**: every
     one is a plain module-attribute READ (a test constructing a guard for
     an assertion, or naming a constant), never a patch. ``asyncio``'s hit
     patches an attribute OF the shared ``asyncio`` module object, which is
     the same object in every importer.

10. **1 ``partial(LibraryScreen.<name>, self, ...)`` target -- a spelling of
    classes 2/3 that this task's FIRST census could not see, and that its own
    BATTERY caught rather than its static sweep.** The census behind classes 2
    and 3 walked every bare ``self`` ``ast.Name`` and asked what CALL it was a
    direct argument of; where that call's own ``func`` spelled
    ``LibraryScreen.<x>``, both ends were excluded. That question is answered
    "``partial``" for ``partial(LibraryScreen._restore_library_notes_browse_
    return_receipt, self, browse_receipt)`` -- three arguments, not four -- in
    ``handle_library_notes_filter``
    and ``handle_library_notes_filter_clear`` (both themselves excluded), so
    the TARGET was scored as an ordinary mover. It shipped into the paired
    sweep and produced 4 branch-unique failures, 2 of them
    ``AttributeError: 'types.SimpleNamespace' object has no attribute
    '_notes_controller'`` from
    ``test_library_notes_folder_navigator.py::test_clearing_filter_restores_
    same_epoch_browse_receipt_without_touching_ranges`` -- the delegator
    running with a fake ``self``.
    ``_restore_library_notes_browse_return_receipt`` is excluded; no mover
    calls it, so it needed no binding. **The standing correction, and it is
    both stronger and cheaper than enumerating call shapes: census EVERY
    ``LibraryScreen.<name>`` ``ast.Attribute`` reference anywhere in
    ``library_screen.py``, whatever expression encloses it.** That form is
    exhaustive by construction -- it cannot be defeated by ``partial``, by a
    variable assignment, by a list literal or by whatever wrapper the next
    refactor introduces. Run that way over the parent tree -- the WHOLE
    module, not only the class body -- it returns **27 targets**, of which 22
    are notes candidates and exactly one was a mover: this name. Both figures
    belong in the record: the direct-call-argument census found **20 of the
    22**, and the two it missed were ``_focus_library_notes_tree_after_page``
    (already excluded as a monkeypatch, so its miss was harmless and
    over-determined) and this one, which was not.

11. **1 test-bound-and-captured exclusion.** ``_exit_library_note_editor_
    guarded`` is awaited directly on a REAL screen by
    ``test_library_notes_reader.py:1532`` (``assert await screen._exit_
    library_note_editor_guarded() is False``, inside a test that also
    instance-patches ``screen._save_library_note``), and
    ``LibraryScreen.__init__`` injects it into ANOTHER controller as a named
    dependency (``library_screen.py:3223-3225``). It is held by recipe SS3's
    conservative OPENING rule -- **a name a test binds or captures keeps its
    call graph screen-routed until that subsystem's cleanup PR retargets the
    fixtures** -- not by a demonstrated bypass, and it is a MOVE candidate
    for a later series once those fixtures retarget, exactly as the media
    series disclosed for 7 of its own 16.

    **CORRECTION, review round -- the reason this exclusion originally
    carried was WRONG, and recipe SS3's "a wrong reason is worse than a thin
    one" is why it is rewritten here rather than quietly left standing.**
    The draft justified it as recipe SS3's TENTH shape (the media series'
    Form E, callback identity): that
    ``Tests/UI/test_screen_navigation.py:3225``'s ``focus_calls == [screen.
    _restore_library_notes_focus_identity]`` would compare against a
    CONTROLLER-bound method once the scheduling body moved. **It would not.**
    Read at the tree rather than inferred from the assertion text, the
    callback that assertion actually receives is ``finish_list_projection``
    -- a CLOSURE defined inside ``_exit_library_note_editor_guarded`` -- so
    the comparison never involved a bound method of anything, and no move
    could have changed which object it captures. **And the test is RED at the
    parent, on that exact assertion**, byte-identically (verified in an
    isolated worktree at ``afaf2320c``: ``At index 0 diff: <function
    LibraryScreen._exit_library_note_editor_guarded.<locals>.finish_list_
    projection> != <bound method ...._restore_library_notes_focus_
    identity>``). ``test_screen_navigation.py`` is on recipe SS7's documented
    list with a stable 32-name failure set across trees, so this red was
    never evidence about this move at all. The exclusion is retained -- on
    the rule above, which does govern -- and the Form-E mechanism claim is
    withdrawn. **Notes has ZERO Form-E callback-identity carriers**; the
    census that would find one (a test comparing a captured callback against
    ``<receiver>.<cluster-name>`` as a bare attribute) returned exactly this
    one candidate, and reading it disqualified it.

**The bare-``self`` census, both figures.** Recipe SS3's standing correction
after the media series' ``ancestors`` incident is to census EVERY bare
``self`` ``ast.Name`` in a moved body that is not the receiver of an
attribute access -- exhaustive by construction, rather than enumerating
comparison operators. Run over all **285 candidates** it returns **174
occurrences** in 74 methods; run over the **final 185 movers** it returns
**37**: 31 ``_sync_library_canvas(self, "notes", ...)`` duck-typed forwards
and 6 ``getattr(self, "<literal>")`` reads, every one of them bound. Both
figures are stated because only the pair shows the census working. The
difference is entirely classes 2 and 3 above -- the unbound
``LibraryScreen.<x>(self)`` family -- plus the 47 ``getattr(self, ...)``
reads inside methods excluded on other grounds. **Zero identity comparisons
(``is``/``is not``) and zero ``ancestors`` membership tests survive into the
mover set**: the screen carries 11 such sites, and every one of them lives
in a NON-candidate method (``_library_emergency_return_eligibility``,
``_library_ref_is_live``, ``on_descendant_focus``, and eight
media/prompts/skills-named methods). The four ``event.control is
self._library_file_notes_workspace`` comparisons that DO sit inside movers
compare against a ``LibraryNotesState`` FIELD, which resolves through this
controller's own shim loop to the identical object.

**Byte-for-byte canon** (moved bodies never edited -- every name they
reference that is not this controller's own state is rebound under the SAME
name, per the two binding kinds; see ``LibraryMediaController.__init__`` and
``ConsoleDictationController.__init__`` for the sibling worked examples).
The binding surface was derived MECHANICALLY, by walking all 185 moved
bodies for every ``self.<attr>`` load/store AND every ``getattr(self,
"<literal>")`` call, then subtracting this controller's own 100 state fields
and the movers themselves -- **99 names** -- and then adding **3 more the
walk cannot see**, for **102**, every one pinned in
``test_notes_controller_binds_every_name_its_moved_bodies_use``:

1. **Framework services** (``app``, ``app_instance``, ``call_after_refresh``,
   ``call_later``, ``focus_chain``, ``focused``, ``is_mounted``,
   ``is_running``, ``query``, ``query_one``, ``refresh``,
   ``register_footer_shortcuts``, ``run_worker``, ``set_focus``, ``watch``,
   and the base screen's ``_footer_shortcut_registration``) are live-read
   from the screen via ``@property`` on every access -- never snapshotted.
   ``focused`` is here for the reason the skills series established: movers
   reach it, and an unbound ``getattr(self, "focused", None)`` returns its
   default silently, forever.
2. **Everything else** is a NAMED constructor dependency: (b) 10 shared
   shell state accessors this cluster READS and never writes -- including
   two OTHER subsystems' state objects (``_media_state``, ``_prompts_state``,
   ``_rag_search_state``) that notes-named guards read without owning; (b')
   **6 it also WRITES** (``_library_canvas_resync_pending``,
   ``_library_navigation_context_generation``,
   ``_library_notes_programmatic_focus_target``,
   ``_library_notes_restoring_focus``, ``_library_selected_row_id``,
   ``_pending_library_source_open``) -- getter **and** setter. Two of those
   six are task 1's own BLOCKED fields: they carry a notes name and this
   cluster writes them, but ``library_media_controller.py`` binds each with a
   setter too, which is exactly why they stayed shell-owned; (c) 3 wiring
   accessors for the prior-extracted coordinator instances task 1 kept off
   ``LibraryNotesState`` (``_library_note_session`` -- 30 movers, this
   cluster's most-referenced name -- ``_library_notes_sync_controller`` at
   19 and ``_library_note_import_controller`` at 14); (a)/(e) 66 named
   late-binding callables for the general Library-wide shell helpers and for
   the exclusions above that a MOVER still calls internally -- each a
   ``lambda`` re-reading ``screen.<name>`` on every invocation, at CALL time,
   which is exactly why every bypass fixture named above keeps working
   unmodified after this move.

**The three bindings a ``self.<attr>`` walk cannot produce, and the
precedent that already knew about two of them.**
``_library_canvas_projection_depth`` and ``_library_canvas_resync_pending``
appear in NO moved body. They are read and written by the SHARED
``_sync_library_canvas`` dispatcher, off the bare ``self`` 26 movers hand it
-- so on the controller they resolve against the CONTROLLER, not the screen.
The first is read as ``getattr(screen,
"_library_canvas_projection_depth", 0)``: unbound, it returns 0 forever,
permanently disabling the projection-replay branch with no exception and no
red test anywhere in the standard battery. ``is_running`` is the third, for
the same reason (``screen.is_running`` at ``canvas_sync.py:535``). The
conversations and media controllers each found and bound the identical
``projection_depth``/``resync_pending`` pair, so this is a re-derivation of
a known lesson: **any controller whose movers forward bare ``self`` into
``_sync_library_canvas`` must read that dispatcher's own body for its
``kind``, because the recipe's ``self.<attr>`` census over the moved bodies
structurally cannot see it.** The full ``kind == "notes"`` path needs 16
names off the object it is handed; the other 13 are covered
(``query_one``, ``query``, ``refresh``, ``call_after_refresh``, ``app`` as
framework services; ``_library_notes_focus_intent_generation`` through this
controller's state shim loop; ``_library_notes_list_canvas_kwargs``,
``_library_note_work_pane_kwargs``,
``_restore_library_notes_after_targeted_sync`` as movers;
``_build_library_shell_input``, ``_library_selected_row_id``,
``_active_library_rail``, ``_library_lifecycle``,
``_library_onboarding_all_empty``, ``_capture_library_notes_focus_identity``
and ``_sync_library_notes_reader_layout_from_shell`` as named
dependencies). The sibling dispatcher ``_apply_library_row_toggle``, which
``handle_library_notes_row`` forwards into, is not a concern here:
``handle_library_notes_row`` is an unbound-fake-self exclusion and never
moves.

**Zero class-level constants relocated.** Unlike media, no moved body reads
a module-level assignment defined in ``library_screen.py``: all 82 bare
module globals the movers read are ordinary imports there, so this module
imports them from their own homes and ``library_screen.py``'s own import
surface is unchanged. In particular ``_LibraryNotesRestoreGuard`` and
``_LibraryNotesRecomposeCapture`` already live in ``screen_support_types.py``
-- had they been defined in ``library_screen.py`` this controller would have
needed a relocation, as the media series needed for its four
``_MEDIA_VIEW_*``/``_ANALYZE_ORIGIN_*`` constants.

**Construction order and import shape.** ``LibraryScreen.__init__`` builds
``self._notes_controller`` right after ``self._media_controller``, matching
every other controller in that file, and the controller class is imported
**function-locally**, inside ``__init__``'s established lazy-import block --
never at module level. That is a hard constraint of this wave, not a style
preference: ``library_screen.py`` is deliberately absent from the
``_ui_ready`` boot-budget snapshot
(``Tests/Performance/boot_budget_snapshots/ui_ready_modules.txt``), and both
``Tests/Packaging/test_library_preimport_closure.py`` (whose deferred-suffix
tuple this commit extends with ``"notes"``) and
``Tests/Performance/test_ui_ready_module_census.py`` enforce it.

This subsystem's OWN state (every flat notes field name the moved bodies
reference -- all 100, across FOUR prefix families, resolved by task 1's
single-source ``notes_state_shim_attr()``) is exposed through a generated
property loop reading ``self._notes_state_accessor().<field>`` -- the same
generator shape task 1 installed on ``LibraryScreen`` (task 3 deletes that
screen block once this controller's own copy makes it dead).
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import re
from collections.abc import Awaitable, Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING

from loguru import logger
from textual import on
from textual.containers import Horizontal
from textual.css.query import NoMatches, QueryError
from textual.widget import Widget
from textual.widgets import Button, Input, OptionList, Static, TextArea

from ...DB.ChaChaNotes_DB import ConflictError
from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...config import get_cli_setting
from ...Library.library_browse_location import (
    browse_start_directory,
    claim_browse_directory,
    picker_recent_context,
    remember_browse_directory,
)
from ...Library.library_export_scope import ExportScope
from ...Library.library_note_import_state import (
    LibraryNoteImportSnapshot,
    NoteImportPhase,
)
from ...Library.library_notes_lasting_sync_state import (
    LASTING_SYNC_BACK_TO_ROOTS_LABEL,
    LibraryNotesLastingSyncSnapshot,
)
from ...Library.library_notes_session import (
    ConflictAction,
    ConflictOutcomeKind,
    DestructiveAdmission,
    DestructiveAdmissionOutcomeKind,
    DestructiveKind,
    NoteFlushOutcomeKind,
    NoteSaveOutcome,
    NoteSaveOutcomeKind,
)
from ...Library.library_notes_state import (
    LIBRARY_NOTES_TRASH_PAGE_SIZE,
    LibraryNotesTrashState,
    library_notes_trash_last_page,
    LibraryNoteDeleteReceipt,
    LibraryNoteEditorState,
    LibraryNotesFocusIdentity,
    LibraryNotesOperationState,
    build_library_note_editor_state,
    build_library_notes_trash_state,
    build_note_export_content,
    notes_autosave_status_text,
)
from ...Library.library_notes_tree_paging import NotesBranchKey
from ...Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
    LIBRARY_ROW_CREATE_NOTE,
    build_library_shell_state,
)
from ...Notes.note_folder_models import NoteFolderChildPage
from ...Third_Party.textual_fspicker import FileSave, SelectDirectory
from ...Utils.adaptive_reader_state import (
    AdaptiveReaderEffectiveLayout,
    AdaptiveReaderLayoutPreferences,
    PaneName,
    resolve_adaptive_reader_layout,
)
from ...Widgets.Library import (
    LibraryAdaptiveReaderShell,
    LibraryMediaCanvas,
    LibraryNoteWorkPane,
    LibraryNotesCanvas,
    LibraryRail,
)
from ...Widgets.Library.library_canvas_sync import PostRecomposeCallback
from ...Widgets.Library.library_file_notes_events import (
    FileNotesEditableOpened,
    FileNotesIdentityCleared,
    FileNotesReloadConfirmationChanged,
    FileNotesRootChanged,
)
from ...Widgets.Library.library_note_import_canvas import LibraryNoteImportCanvas
from ...Widgets.Library.library_notes_add_from_files_canvas import (
    LibraryNotesAddFromFilesCanvas,
)
from ...Widgets.Library.library_notes_canvas import (
    LIBRARY_NOTE_BACKLINK_DISPLAY_CAP,
    PURGE_BUSY_NOTICE,
    PURGE_CONFIRM_LABEL,
    PURGE_CONFIRM_TITLE,
    RESTORE_BUSY_NOTICE,
    LibraryNotePresentationState,
    NoteEditorTextArea,
    note_title_tiebreak_suffix,
    notes_sort_is_blocked,
    purge_confirm_copy,
    purge_notice,
    resolve_database_note_status_channels,
)
from ...Widgets.Library.library_note_link_picker import (
    MAX_VISIBLE_ROWS as LIBRARY_NOTE_LINK_PICKER_ROWS,
    LibraryNoteLinkPicker,
    LinkCandidate,
)
from ...Utils.fts5_match_forms import (
    NOTES_FILTER_MIN_PREFIX_CHARS as LIBRARY_NOTE_LINK_PICKER_MIN_QUERY,
)
from ...Notes.note_link_policy import link_kind, link_notice_text
from ...Notes.notes_scope_service import (
    PURGE_REFUSED_SYNC_UNKNOWN,
    NotePurgeRefusedError,
)
from ...runtime_policy.types import PolicyDeniedError
from ...Notes.note_import_plan_models import (
    note_link_entries,
    stored_note_link,
    wikilink_completion_context,
)
from ...Widgets.Library.library_notes_sync_roots_canvas import (
    LibraryNotesSyncRootsCanvas,
)
from .canvas_sync import (
    _apply_library_row_toggle,
    _previous_folder_row_above,
    _sync_library_canvas,
)
from .library_notes_state import LibraryNotesState, notes_state_shim_attr, uses_server_notes_source
from . import library_notes_sync_attention as notes_sync_attention
from .library_notes_work_session import (
    NotesWorkSessionEvent,
    NotesWorkSessionPhase,
    reduce_notes_work_session,
)
from .screen_constants import (
    LIBRARY_FILE_NOTES_READER_PROFILE,
    LIBRARY_NOTES_COMPACT_BREAKPOINT,
    LIBRARY_NOTES_FULL_CANVAS_VIEWS,
    LIBRARY_NOTES_SOURCE_DATABASE,
    LIBRARY_NOTES_SOURCE_FILES,
    LIBRARY_NOTE_BLANK_SEED_TITLE,
)
from .screen_helpers import _library_screen_is_current
from .screen_support_types import (
    LibraryEntryReconcileResult,
    _LibraryNotesRecomposeCapture,
    _LibraryNotesRestoreGuard,
)

if TYPE_CHECKING:
    from ..Screens.library_screen import LibraryScreen


#: Commits one folder-tree mutation: patches the branches the operation
#: touched, reloads exactly those slices, and settles the selection.
#: ``(operation, payload, *, before, result, partial, destination_membership)``
#: -- see ``LibraryScreen._reconcile_library_notes_tree_mutation``, the only
#: implementation, which every screen wiring this controller must match.
LibraryNotesTreeMutationReconciler = Callable[..., Awaitable[None]]

#: TASK-34000.71 AC#4: how long Add from files… waits for a notes-sync start
#: the Library scheduled lazily to settle before painting the chooser. On a
#: no-root profile that start is one ``Path.exists`` on a thread, so the
#: chooser paints Keep a folder synced available on its first frame; a
#: configured profile's full start that outlives the wait paints the honest
#: not-ready option, and the start's done-callback repaints it when it lands.
_NOTES_SYNC_START_SETTLE_SECONDS = 0.5


def _notes_noun(count: int) -> str:
    """``note`` or ``notes`` for a bulk receipt's count (TASK-34000.29 N-14)."""
    return "note" if count == 1 else "notes"


#: PR #3423 re-review N-3: why a bulk keyword change left a note as it was,
#: said after the receipt's count (the runtime policy's refusal says its own
#: sentence, ``PolicyDeniedError.user_message``).
BULK_KEYWORD_OPEN_NOTE_BUSY = "The open note has unsaved changes."
BULK_KEYWORD_SYNC_NOT_READY = (
    "Sync v2 is not ready to carry note keywords yet — see Manual Sync in "
    "Settings."
)


def _bulk_keyword_refusal_reason(error: BaseException) -> str:
    """The sentence a bulk keyword receipt names for ``error``, or ``""``.

    A policy refusal carries its own sentence. A Sync v2 profile whose Notes
    organization group is not ready raises a plain ``ValueError`` from
    ``NotesOrganizationSyncService._require_ready``, recognised by its text.
    Anything else stays a bare count.
    """
    if isinstance(error, PolicyDeniedError):
        return str(error.user_message or "").strip()
    if isinstance(error, ValueError) and "organization group is not ready" in str(
        error
    ):
        return BULK_KEYWORD_SYNC_NOT_READY
    return ""


#: TASK-34000.29 8b (ruling T8b-e): how many screen layout passes a Trash
#: landing's keep-in-view waits for its control to hold focus with a layout
#: (a pruning sync's replay putting focus back, the new list's first layout).
#: Counted in layout passes since PR #3423 rebase 21: refreshes ran out in ms.
_TRASH_LANDING_SETTLE_DEFERRALS = 5

#: PR #3423 rebase 21 fix round 1 (review M-2): the separate, generous bound
#: on the layout passes a keep-in-view waits while the Trash's canvas has a
#: Notes sync queued or a recompose running. Those waits end when that
#: recompose runs, but only by convention: ``LibraryNotesCanvas.sync_state``'s
#: ``lasting_add`` branch can leave a queued follow-up with no recompose, and
#: then the flag never clears and the offset would stay withheld until input.
_TRASH_LANDING_RESYNC_WAITS = 4 * _TRASH_LANDING_SETTLE_DEFERRALS


def _is_framework_focus_landing(host: Any, focused: Any) -> bool:
    """Whether focus sits where Textual parked it, not where anyone put it.

    Nothing focused, or the reset landing a Notes canvas recorded while it
    pruned its focused child (``LibraryScreen._library_notes_reset_landing_
    canvas``). A host without a screen (a test fake) has no such landing.
    """
    if focused is None:
        return True
    reset_landing = getattr(
        getattr(host, "_screen", None), "_library_notes_reset_landing_canvas", None
    )
    return bool(callable(reset_landing) and reset_landing(focused) is not None)


class LibraryNotesController:
    """Owns the Library Notes cluster (185 methods).

    Holds no state of its own beyond what it reads and writes through
    ``LibraryNotesState`` (via the injected accessor) and the shared
    shell/framework/wiring bindings below. ``LibraryScreen`` constructs
    exactly one of these, in ``__init__`` right after
    ``self._media_controller``, and keeps a one-line delegator for every one
    of the 185 original names this cluster moved -- task 3 (the cleanup PR,
    notes series 3/N) prunes the ones nothing external reaches.
    """

    #: task-32640: where the open note lives, as ``(path, written,
    #: attention)`` -- TASK-34000.2 added whether its sync folder is held.
    #: ``_begin_library_note_load`` re-seeds it per note, but the editor's
    #: presentation state is also built on paths that never ran that load
    #: (creating a note, then discarding it), where an instance attribute
    #: set only there is missing and the whole screen fails to compose.
    #: Measured: ``AttributeError: 'LibraryNotesController' object has no
    #: attribute '_library_note_location'`` ->
    #: "This screen failed to load." in
    #: ``test_a_whitespace_only_title_then_escape_shows_the_discard_receipt``.
    _library_note_location: tuple[str, str, bool] = ("", "", False)

    #: TASK-34000.29 (review R0 M-1, ruling T7-f): a visit's full tree reload
    #: that ``_refresh_library_visit_surfaces`` held back because a Notes
    #: mutation owned the interlock. The interlock's release runs it once
    #: (``_release_library_notes_mutation``); any full reload clears it.
    _tree_reload_owed: bool = False

    #: TASK-34000.30 (N-37): whether the last Folder files layout was resolved
    #: with no folder linked. The first linked resolve after it drops the
    #: unlinked layout as hysteresis (``_library_file_notes_layout_previous``).
    _file_notes_layout_was_unlinked: bool = False

    #: TASK-34000.30 final review I-1: the user focus-intent generation at the
    #: last unlinked Folder files resolve. Equal at the first linked resolve,
    #: no click or key has moved focus since the arrival landed it.
    _file_notes_unlinked_focus_generation: int = -1

    #: TASK-34000.29 (N-29, ruling T8-d): a Trash page read a Previous/Next
    #: press asked for while a Restore held the interlock -- the pressed
    #: control's role, run once by the release. Queued, never dropped: the
    #: press already moved ``trash_page``.
    _trash_reload_owed: str = ""

    #: TASK-34000.29 (ruling T8-d): the Trash role focus belongs on after the
    #: last Previous/Next/Restore press (or a reopen over another page). Its
    #: lifetime (ruling T8-f, review R0 m-3): from that press until the next
    #: real input (``LibraryScreen._withdraw_library_notes_pending_focus_
    #: handoffs`` clears it from every real-input site), the next open, or
    #: leaving the view -- it is NOT consumed when it lands. Every follow-up
    #: sync in that window that captures a roleless landing falls back to it,
    #: while the explicit landing (``_land_library_notes_trash_focus``) fires
    #: at most once per press: only from the ``then=`` of the one read the
    #: press starts, which a newer read cancels before it runs. Not the
    #: focus-intent generation: every reload prunes the focused control and
    #: Textual's reset of focus onto a pane grip bumps that generation too,
    #: which vetoed every landing (traced). It is also what a capture that
    #: read that grip falls back to in the Trash region, so a replay a later
    #: sync replaced still lands on the right row (with the generation as the
    #: veto, 18 of 24 runs under 8-way load ended on the first row).
    #: Ruling T8-j (review R3-1): while a read's landing settles -- from its
    #: page's publish until that landing's keep-in-view has run -- no capture
    #: records the Trash list's scroll offset (``_trash_landing_settling``).
    _trash_focus_role: str = ""
    #: The owed role whose read has published and whose keep-in-view has not
    #: run yet; honoured only while it is still the owed role, and dropped by
    #: the keep-in-view, by every press that arms a role (the open among
    #: them) and by leaving the view. TASK-34000.29 8b (ruling T8b-e): every
    #: landing raises it too (a Restore's or a purge's same-page landing,
    #: parked R4-2), and it is also dropped by the real-input withdrawal and
    #: by a landing that runs for another role -- the one settling was
    #: replaced and will never run (parked R4-1), and by a read that
    #: publishes with no landing of its own (review R0, the R4 residual).
    _trash_landing_settling: str = ""
    #: Review R0, m-8: a Delete forever confirm is up. A second ``x`` or
    #: click while it is never stacks another; its answer clears this.
    _trash_purge_confirm_open: bool = False
    #: TASK-34000.30 N-27 (review I-1): the imported note "View N imported
    #: notes" owes focus to once its reveal settles. From the arrival until
    #: that focus lands, a newer arrival, or real input (``LibraryScreen.
    #: _withdraw_library_notes_pending_focus_handoffs`` clears it from every
    #: real-input site, as it does ``_trash_focus_role``). Not the first-row
    #: landing's arm: its 2 s settle timer disarms that too, and a reveal that
    #: outlived the window left the note unfocused with no key pressed.
    _import_reveal_note_id: str = ""
    _trash_deletion_sequence: int | None = None

    def __init__(
        self,
        screen: "LibraryScreen",
        *,
        notes_state_accessor,
        # -- shared shell state this cluster READS (group (b), getter-only).
        library_canvas_projection_depth_accessor,
        library_lifecycle_accessor,
        library_note_dirty_accessor,
        library_note_version_accessor,
        library_onboarding_all_empty_accessor,
        library_rail_collapsed_accessor,
        library_snapshot_state_generation_accessor,
        local_source_counts_accessor,
        local_source_records_accessor,
        media_state_accessor,
        prompts_state_accessor,
        rag_search_state_accessor,
        # -- shared shell state this cluster also WRITES (group (b'),
        #    getter + setter; the mechanical binding census found exactly
        #    6 such names.
        library_canvas_resync_pending_accessor,
        set_library_canvas_resync_pending,
        library_navigation_context_generation_accessor,
        set_library_navigation_context_generation,
        library_notes_programmatic_focus_target_accessor,
        set_library_notes_programmatic_focus_target,
        library_notes_restoring_focus_accessor,
        set_library_notes_restoring_focus,
        library_selected_row_id_accessor,
        set_library_selected_row_id,
        pending_library_source_open_accessor,
        set_pending_library_source_open,
        # -- the 3 prior-extracted notes WIRING coordinator instances task 1
        #    deliberately kept off `LibraryNotesState` (group (c)).
        library_note_import_controller_accessor,
        library_note_session_accessor,
        library_notes_sync_controller_accessor,
        # -- screen-resident methods a moved body still calls: general
        #    Library-wide shell helpers and named late-binding callables
        #    for this cluster's own exclusions (groups (a) and (e)).
        acknowledge_library_destination_change,
        active_library_rail,
        advance_library_stage_interaction,
        apply_library_emergency_geometry,
        apply_library_notes_stage_visibility,
        apply_library_notes_stage_visibility_for_resize,
        arm_library_list_entry_focus,
        arm_library_note_editor,
        begin_library_note_create,
        build_library_notes_state,
        build_library_notes_tree_projection,
        build_library_shell_input,
        capture_library_notes_browse_return_receipt,
        capture_library_notes_focus_identity,
        compose_library_rail_top_action,
        compose_workspaces_rail_body,
        create_library_note,
        delete_library_note_claimed,
        discard_new_library_note,
        exit_library_note_editor_guarded,
        file_notes_active,
        flush_library_note_save,
        focus_library_control,
        hide_library_adaptive_reader_rail_collapse,
        invalidate_library_workspace_depth_state,
        library_compose_scoped_ref,
        library_entry_route_key,
        library_header_line,
        library_layout_ref,
        library_note_keywords_from_input,
        library_note_template_fields,
        library_notes_compact_stage_applies,
        library_notes_compact_workflow_active,
        library_notes_focused_task_active,
        library_notes_footer_shortcuts,
        library_notes_restore_guard_is_current,
        library_notes_workflow_active,
        library_rail_preferences,
        library_rail_search_placeholder,
        library_rail_search_value,
        library_workspace_depth_state,
        locate_library_notes_tree_target,
        open_library_export_canvas,
        patch_library_note_list_from_session,
        project_library_media_stage_classes,
        push_library_note_import_picker,
        reconcile_library_notes_tree_mutation: LibraryNotesTreeMutationReconciler,
        refresh_library_note_detail,
        refresh_local_source_snapshot,
        register_footer_shortcuts,
        replace_library_canvas_child,
        request_library_notes_tree_initial_load,
        request_library_notes_tree_slice,
        return_to_library_database_notes,
        run_library_service_call,
        save_library_note,
        schedule_library_note_autosave,
        select_library_rail_row,
        set_library_destination_with_conversation_fence,
        source_record_id,
        supersede_library_notes_navigation,
        sync_library_ingest_rail_for_width,
        sync_library_notes_reader_layout_from_shell,
        sync_library_ordinary_rail_width_contract,
        transition_library_notes_presentation,
        write_library_note_export_file,
    ) -> None:
        """Build the controller and bind everything its moved bodies need.

        Every one of the 185 method bodies below is a byte-for-byte copy of
        the pre-extraction ``LibraryScreen`` method: no internal line was
        edited to retarget a call or an attribute. That is possible because
        this constructor binds every name those bodies reference that is not
        this controller's own state, under the SAME name the original method
        used. See the module docstring for the binding kinds this follows and
        the full per-parameter derivation.

        Args:
            screen: The Library screen. Used ONLY for the sixteen framework
                services below (``app``, ``app_instance``,
                ``call_after_refresh``, ``call_later``, ``focus_chain``,
                ``focused``, ``is_mounted``, ``is_running``, ``query``,
                ``query_one``, ``refresh``, ``register_footer_shortcuts``,
                ``run_worker``, ``set_focus``, ``watch``, and the base
                screen's own ``_footer_shortcut_registration``) -- this
                cluster owns no DOM of its own.
            notes_state_accessor: Returns the live ``LibraryNotesState``
                (``LibraryScreen._notes_state``, task 1). Backs every
                generated flat notes-field property below.
        """
        self._screen = screen
        self._notes_state_accessor = notes_state_accessor
        self._library_canvas_projection_depth_accessor = library_canvas_projection_depth_accessor
        self._library_lifecycle_accessor = library_lifecycle_accessor
        self._library_note_dirty_accessor = library_note_dirty_accessor
        self._library_note_version_accessor = library_note_version_accessor
        self._library_onboarding_all_empty_accessor = library_onboarding_all_empty_accessor
        self._library_rail_collapsed_accessor = library_rail_collapsed_accessor
        self._library_snapshot_state_generation_accessor = library_snapshot_state_generation_accessor
        self._local_source_counts_accessor = local_source_counts_accessor
        self._local_source_records_accessor = local_source_records_accessor
        self._media_state_accessor = media_state_accessor
        self._prompts_state_accessor = prompts_state_accessor
        self._rag_search_state_accessor = rag_search_state_accessor
        self._library_canvas_resync_pending_accessor = library_canvas_resync_pending_accessor
        self._set_library_canvas_resync_pending_fn = set_library_canvas_resync_pending
        self._library_navigation_context_generation_accessor = library_navigation_context_generation_accessor
        self._set_library_navigation_context_generation_fn = set_library_navigation_context_generation
        self._library_notes_programmatic_focus_target_accessor = library_notes_programmatic_focus_target_accessor
        self._set_library_notes_programmatic_focus_target_fn = set_library_notes_programmatic_focus_target
        self._library_notes_restoring_focus_accessor = library_notes_restoring_focus_accessor
        self._set_library_notes_restoring_focus_fn = set_library_notes_restoring_focus
        self._library_selected_row_id_accessor = library_selected_row_id_accessor
        self._set_library_selected_row_id_fn = set_library_selected_row_id
        self._pending_library_source_open_accessor = pending_library_source_open_accessor
        self._set_pending_library_source_open_fn = set_pending_library_source_open
        self._library_note_import_controller_accessor = library_note_import_controller_accessor
        self._library_note_session_accessor = library_note_session_accessor
        self._library_notes_sync_controller_accessor = library_notes_sync_controller_accessor
        self._acknowledge_library_destination_change_fn = acknowledge_library_destination_change
        self._active_library_rail_fn = active_library_rail
        self._advance_library_stage_interaction_fn = advance_library_stage_interaction
        self._apply_library_emergency_geometry_fn = apply_library_emergency_geometry
        self._apply_library_notes_stage_visibility_fn = apply_library_notes_stage_visibility
        self._apply_library_notes_stage_visibility_for_resize_fn = apply_library_notes_stage_visibility_for_resize
        self._arm_library_list_entry_focus_fn = arm_library_list_entry_focus
        self._arm_library_note_editor_fn = arm_library_note_editor
        self._begin_library_note_create_fn = begin_library_note_create
        self._build_library_notes_state_fn = build_library_notes_state
        self._build_library_notes_tree_projection_fn = build_library_notes_tree_projection
        self._build_library_shell_input_fn = build_library_shell_input
        self._capture_library_notes_browse_return_receipt_fn = capture_library_notes_browse_return_receipt
        self._capture_library_notes_focus_identity_fn = capture_library_notes_focus_identity
        self._compose_library_rail_top_action_fn = compose_library_rail_top_action
        self._compose_workspaces_rail_body_fn = compose_workspaces_rail_body
        self._create_library_note_fn = create_library_note
        self._delete_library_note_claimed_fn = delete_library_note_claimed
        self._discard_new_library_note_fn = discard_new_library_note
        self._exit_library_note_editor_guarded_fn = exit_library_note_editor_guarded
        self._file_notes_active_fn = file_notes_active
        self._flush_library_note_save_fn = flush_library_note_save
        self._focus_library_control_fn = focus_library_control
        self._hide_library_adaptive_reader_rail_collapse_fn = hide_library_adaptive_reader_rail_collapse
        self._invalidate_library_workspace_depth_state_fn = invalidate_library_workspace_depth_state
        self._library_compose_scoped_ref_fn = library_compose_scoped_ref
        self._library_entry_route_key_fn = library_entry_route_key
        self._library_header_line_fn = library_header_line
        self._library_layout_ref_fn = library_layout_ref
        self._library_note_keywords_from_input_fn = library_note_keywords_from_input
        self._library_note_template_fields_fn = library_note_template_fields
        self._library_notes_compact_stage_applies_fn = library_notes_compact_stage_applies
        self._library_notes_compact_workflow_active_fn = library_notes_compact_workflow_active
        self._library_notes_focused_task_active_fn = library_notes_focused_task_active
        self._library_notes_footer_shortcuts_fn = library_notes_footer_shortcuts
        self._library_notes_restore_guard_is_current_fn = library_notes_restore_guard_is_current
        self._library_notes_workflow_active_fn = library_notes_workflow_active
        self._library_rail_preferences_fn = library_rail_preferences
        self._library_rail_search_placeholder_fn = library_rail_search_placeholder
        self._library_rail_search_value_fn = library_rail_search_value
        self._library_workspace_depth_state_fn = library_workspace_depth_state
        self._locate_library_notes_tree_target_fn = locate_library_notes_tree_target
        self._open_library_export_canvas_fn = open_library_export_canvas
        self._patch_library_note_list_from_session_fn = patch_library_note_list_from_session
        self._project_library_media_stage_classes_fn = project_library_media_stage_classes
        self._push_library_note_import_picker_fn = push_library_note_import_picker
        self._reconcile_library_notes_tree_mutation_fn = (
            reconcile_library_notes_tree_mutation
        )
        self._refresh_library_note_detail_fn = refresh_library_note_detail
        self._refresh_local_source_snapshot_fn = refresh_local_source_snapshot
        self._register_footer_shortcuts_fn = register_footer_shortcuts
        self._replace_library_canvas_child_fn = replace_library_canvas_child
        self._request_library_notes_tree_initial_load_fn = request_library_notes_tree_initial_load
        self._request_library_notes_tree_slice_fn = request_library_notes_tree_slice
        self._return_to_library_database_notes_fn = return_to_library_database_notes
        self._run_library_service_call_fn = run_library_service_call
        self._save_library_note_fn = save_library_note
        self._schedule_library_note_autosave_fn = schedule_library_note_autosave
        self._select_library_rail_row_fn = select_library_rail_row
        self._set_library_destination_with_conversation_fence_fn = set_library_destination_with_conversation_fence
        self._source_record_id_fn = source_record_id
        self._supersede_library_notes_navigation_fn = supersede_library_notes_navigation
        self._sync_library_ingest_rail_for_width_fn = sync_library_ingest_rail_for_width
        self._sync_library_notes_reader_layout_from_shell_fn = sync_library_notes_reader_layout_from_shell
        self._sync_library_ordinary_rail_width_contract_fn = sync_library_ordinary_rail_width_contract
        self._transition_library_notes_presentation_fn = transition_library_notes_presentation
        self._write_library_note_export_file_fn = write_library_note_export_file

    # -- framework services: live-read properties, never snapshotted ------

    @property
    def _library_list_entry_focus_owner(self) -> "LibraryScreen":
        return self._screen

    @property
    def _footer_shortcut_registration(self) -> Any:
        return self._screen._footer_shortcut_registration

    @property
    def app(self) -> Any:
        return self._screen.app

    @property
    def app_instance(self) -> Any:
        return self._screen.app_instance

    @property
    def call_after_refresh(self) -> Any:
        return self._screen.call_after_refresh

    @property
    def call_later(self) -> Any:
        return self._screen.call_later

    @property
    def focus_chain(self) -> Any:
        return self._screen.focus_chain

    @property
    def focused(self) -> Any:
        return self._screen.focused

    @property
    def is_mounted(self) -> Any:
        return self._screen.is_mounted

    @property
    def is_running(self) -> Any:
        return self._screen.is_running

    @property
    def query(self) -> Any:
        return self._screen.query

    @property
    def query_one(self) -> Any:
        return self._screen.query_one

    @property
    def refresh(self) -> Any:
        return self._screen.refresh

    @property
    def register_footer_shortcuts(self) -> Any:
        return self._screen.register_footer_shortcuts

    @property
    def run_worker(self) -> Any:
        return self._screen.run_worker

    @property
    def set_focus(self) -> Any:
        return self._screen.set_focus

    @property
    def watch(self) -> Any:
        return self._screen.watch

    # -- shared shell state, read-only (group (b)) -------------------------

    @property
    def _library_canvas_projection_depth(self) -> Any:
        return self._library_canvas_projection_depth_accessor()

    @property
    def _library_lifecycle(self) -> Any:
        return self._library_lifecycle_accessor()

    @property
    def _library_note_dirty(self) -> Any:
        return self._library_note_dirty_accessor()

    @property
    def _library_note_version(self) -> Any:
        return self._library_note_version_accessor()

    @property
    def _library_onboarding_all_empty(self) -> Any:
        return self._library_onboarding_all_empty_accessor()

    @property
    def _library_rail_collapsed(self) -> Any:
        return self._library_rail_collapsed_accessor()

    @property
    def _library_snapshot_state_generation(self) -> Any:
        return self._library_snapshot_state_generation_accessor()

    @property
    def _local_source_counts(self) -> Any:
        return self._local_source_counts_accessor()

    @property
    def _local_source_records(self) -> Any:
        return self._local_source_records_accessor()

    @property
    def _media_state(self) -> Any:
        return self._media_state_accessor()

    @property
    def _notes_state(self) -> Any:
        """This cluster's OWN state object, under the screen's own name.

        (wave-8 task 3.) No moved body spells ``self._notes_state`` -- every
        one of them reads a flat ``_library_notes_<field>`` property from the
        generated shim loop at the bottom of this file, and that is how the
        byte-for-byte canon keeps them unedited. This accessor exists for the
        SHARED dispatchers in ``canvas_sync.py``, which are handed a bare
        ``self`` by 26 of this cluster's methods (31 call sites), and so have
        to resolve the notes state on EITHER receiver: the screen
        (``LibraryScreen._notes_state``) or this controller. Without it, the
        dotted spellings the cleanup introduced (``_notes_state.row_selection`` in
        ``_apply_library_row_toggle``, ``_notes_state.focus_intent_generation``
        in ``_sync_library_canvas``) resolve on the screen and raise on the
        controller -- an ``AttributeError`` the dispatcher's own
        ``except Exception`` swallows into a full-screen recompose, with no
        exception and no red test. See this series' task-3 report for the
        measured precedent where exactly that happened.
        """
        return self._notes_state_accessor()

    @property
    def _prompts_state(self) -> Any:
        return self._prompts_state_accessor()

    @property
    def _rag_search_state(self) -> Any:
        return self._rag_search_state_accessor()

    # -- shared shell state this cluster also writes (group (b')) ----------

    @property
    def _library_canvas_resync_pending(self) -> Any:
        return self._library_canvas_resync_pending_accessor()

    @_library_canvas_resync_pending.setter
    def _library_canvas_resync_pending(self, value: Any) -> None:
        self._set_library_canvas_resync_pending_fn(value)

    @property
    def _library_navigation_context_generation(self) -> Any:
        return self._library_navigation_context_generation_accessor()

    @_library_navigation_context_generation.setter
    def _library_navigation_context_generation(self, value: Any) -> None:
        self._set_library_navigation_context_generation_fn(value)

    @property
    def _library_notes_programmatic_focus_target(self) -> Any:
        return self._library_notes_programmatic_focus_target_accessor()

    @_library_notes_programmatic_focus_target.setter
    def _library_notes_programmatic_focus_target(self, value: Any) -> None:
        self._set_library_notes_programmatic_focus_target_fn(value)

    @property
    def _library_notes_restoring_focus(self) -> Any:
        return self._library_notes_restoring_focus_accessor()

    @_library_notes_restoring_focus.setter
    def _library_notes_restoring_focus(self, value: Any) -> None:
        self._set_library_notes_restoring_focus_fn(value)

    @property
    def _library_selected_row_id(self) -> Any:
        return self._library_selected_row_id_accessor()

    @_library_selected_row_id.setter
    def _library_selected_row_id(self, value: Any) -> None:
        self._set_library_selected_row_id_fn(value)

    @property
    def _pending_library_source_open(self) -> Any:
        return self._pending_library_source_open_accessor()

    @_pending_library_source_open.setter
    def _pending_library_source_open(self, value: Any) -> None:
        self._set_pending_library_source_open_fn(value)

    # -- prior-extracted notes wiring coordinators (group (c)) -------------

    @property
    def _library_note_import_controller(self) -> Any:
        return self._library_note_import_controller_accessor()

    @property
    def _library_note_session(self) -> Any:
        return self._library_note_session_accessor()

    @property
    def _library_notes_sync_controller(self) -> Any:
        return self._library_notes_sync_controller_accessor()

    # -- screen-resident callables, late-bound (groups (a) and (e)) --------

    @property
    def _acknowledge_library_destination_change(self) -> Any:
        return self._acknowledge_library_destination_change_fn

    @property
    def _active_library_rail(self) -> Any:
        return self._active_library_rail_fn

    @property
    def _advance_library_stage_interaction(self) -> Any:
        return self._advance_library_stage_interaction_fn

    @property
    def _apply_library_emergency_geometry(self) -> Any:
        return self._apply_library_emergency_geometry_fn

    @property
    def _apply_library_notes_stage_visibility(self) -> Any:
        return self._apply_library_notes_stage_visibility_fn

    @property
    def _apply_library_notes_stage_visibility_for_resize(self) -> Any:
        return self._apply_library_notes_stage_visibility_for_resize_fn

    @property
    def _arm_library_list_entry_focus(self) -> Any:
        return self._arm_library_list_entry_focus_fn

    @property
    def _arm_library_note_editor(self) -> Any:
        return self._arm_library_note_editor_fn

    @property
    def _begin_library_note_create(self) -> Any:
        return self._begin_library_note_create_fn

    @property
    def _build_library_notes_state(self) -> Any:
        return self._build_library_notes_state_fn

    @property
    def _build_library_notes_tree_projection(self) -> Any:
        return self._build_library_notes_tree_projection_fn

    @property
    def _build_library_shell_input(self) -> Any:
        return self._build_library_shell_input_fn

    @property
    def _capture_library_notes_browse_return_receipt(self) -> Any:
        return self._capture_library_notes_browse_return_receipt_fn

    @property
    def _capture_library_notes_focus_identity(self) -> Any:
        return self._capture_library_notes_focus_identity_fn

    @property
    def _compose_library_rail_top_action(self) -> Any:
        return self._compose_library_rail_top_action_fn

    @property
    def _compose_workspaces_rail_body(self) -> Any:
        return self._compose_workspaces_rail_body_fn

    @property
    def _create_library_note(self) -> Any:
        return self._create_library_note_fn

    @property
    def _delete_library_note_claimed(self) -> Any:
        return self._delete_library_note_claimed_fn

    @property
    def _discard_new_library_note(self) -> Any:
        return self._discard_new_library_note_fn

    @property
    def _exit_library_note_editor_guarded(self) -> Any:
        return self._exit_library_note_editor_guarded_fn

    @property
    def _file_notes_active(self) -> Any:
        return self._file_notes_active_fn

    @property
    def _flush_library_note_save(self) -> Any:
        return self._flush_library_note_save_fn

    @property
    def _focus_library_control(self) -> Any:
        return self._focus_library_control_fn

    @property
    def _focus_library_choice_strip_active(self) -> Any:
        # TASK-34000.28 (N-30): the Skills/Prompts sort twins hand focus to
        # the open strip's active option through this screen helper; the
        # Notes sort chooser now does the same (a live read, like ``focused``).
        return self._screen._focus_library_choice_strip_active

    @property
    def _hide_library_adaptive_reader_rail_collapse(self) -> Any:
        return self._hide_library_adaptive_reader_rail_collapse_fn

    @property
    def _invalidate_library_workspace_depth_state(self) -> Any:
        return self._invalidate_library_workspace_depth_state_fn

    @property
    def _library_compose_scoped_ref(self) -> Any:
        return self._library_compose_scoped_ref_fn

    @property
    def _library_entry_route_key(self) -> Any:
        return self._library_entry_route_key_fn

    @property
    def _library_header_line(self) -> Any:
        return self._library_header_line_fn

    @property
    def _library_layout_ref(self) -> Any:
        return self._library_layout_ref_fn

    @property
    def _library_note_keywords_from_input(self) -> Any:
        return self._library_note_keywords_from_input_fn

    @property
    def _library_note_template_fields(self) -> Any:
        return self._library_note_template_fields_fn

    @property
    def _library_notes_compact_stage_applies(self) -> Any:
        return self._library_notes_compact_stage_applies_fn

    @property
    def _library_notes_compact_workflow_active(self) -> Any:
        return self._library_notes_compact_workflow_active_fn

    @property
    def _library_notes_focused_task_active(self) -> Any:
        return self._library_notes_focused_task_active_fn

    @property
    def _library_notes_footer_shortcuts(self) -> Any:
        return self._library_notes_footer_shortcuts_fn

    @property
    def _library_notes_restore_guard_is_current(self) -> Any:
        return self._library_notes_restore_guard_is_current_fn

    @property
    def _library_notes_workflow_active(self) -> Any:
        return self._library_notes_workflow_active_fn

    @property
    def _library_rail_preferences(self) -> Any:
        return self._library_rail_preferences_fn

    @property
    def _library_rail_search_placeholder(self) -> Any:
        return self._library_rail_search_placeholder_fn

    @property
    def _library_rail_search_value(self) -> Any:
        return self._library_rail_search_value_fn

    @property
    def _library_workspace_depth_state(self) -> Any:
        return self._library_workspace_depth_state_fn

    @property
    def _locate_library_notes_tree_target(self) -> Any:
        return self._locate_library_notes_tree_target_fn

    @property
    def _open_library_export_canvas(self) -> Any:
        return self._open_library_export_canvas_fn

    @property
    def _patch_library_note_list_from_session(self) -> Any:
        return self._patch_library_note_list_from_session_fn

    @property
    def _project_library_media_stage_classes(self) -> Any:
        return self._project_library_media_stage_classes_fn

    @property
    def _push_library_note_import_picker(self) -> Any:
        return self._push_library_note_import_picker_fn

    @property
    def _reconcile_library_notes_tree_mutation(
        self,
    ) -> LibraryNotesTreeMutationReconciler:
        """The screen's folder-tree mutation reconciler (task-32124).

        Returns:
            The awaitable injected at construction; see
            ``LibraryNotesTreeMutationReconciler`` for its contract.
        """
        return self._reconcile_library_notes_tree_mutation_fn

    @property
    def _refresh_library_note_detail(self) -> Any:
        return self._refresh_library_note_detail_fn

    @property
    def _refresh_local_source_snapshot(self) -> Any:
        return self._refresh_local_source_snapshot_fn

    @property
    def _register_footer_shortcuts(self) -> Any:
        return self._register_footer_shortcuts_fn

    @property
    def _replace_library_canvas_child(self) -> Any:
        return self._replace_library_canvas_child_fn

    @property
    def _request_library_notes_tree_initial_load(self) -> Any:
        return self._request_library_notes_tree_initial_load_fn

    @property
    def _request_library_notes_tree_slice(self) -> Any:
        return self._request_library_notes_tree_slice_fn

    @property
    def _return_to_library_database_notes(self) -> Any:
        return self._return_to_library_database_notes_fn

    @property
    def _run_library_service_call(self) -> Any:
        return self._run_library_service_call_fn

    @property
    def _save_library_note(self) -> Any:
        return self._save_library_note_fn

    @property
    def _schedule_library_note_autosave(self) -> Any:
        return self._schedule_library_note_autosave_fn

    @property
    def _select_library_rail_row(self) -> Any:
        return self._select_library_rail_row_fn

    @property
    def _set_library_destination_with_conversation_fence(self) -> Any:
        return self._set_library_destination_with_conversation_fence_fn

    @property
    def _source_record_id(self) -> Any:
        return self._source_record_id_fn

    @property
    def _supersede_library_notes_navigation(self) -> Any:
        return self._supersede_library_notes_navigation_fn

    @property
    def _sync_library_ingest_rail_for_width(self) -> Any:
        return self._sync_library_ingest_rail_for_width_fn

    @property
    def _sync_library_notes_reader_layout_from_shell(self) -> Any:
        return self._sync_library_notes_reader_layout_from_shell_fn

    @property
    def _sync_library_ordinary_rail_width_contract(self) -> Any:
        return self._sync_library_ordinary_rail_width_contract_fn

    @property
    def _transition_library_notes_presentation(self) -> Any:
        return self._transition_library_notes_presentation_fn

    @property
    def _write_library_note_export_file(self) -> Any:
        return self._write_library_note_export_file_fn

    # -- moved cluster methods (185), byte-for-byte, original file order --
    def _library_note_editor_state(self) -> LibraryNoteEditorState | None:
        """Project the one canonical session snapshot into incumbent canvas state."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            return None
        baseline_state = build_library_note_editor_state(
            {
                "id": snapshot.note_id,
                "title": snapshot.baseline.title,
                "content": snapshot.baseline.body,
                "keywords": snapshot.baseline.keywords,
                "version": snapshot.version,
                "created_at": snapshot.baseline.created_at,
                "last_modified": snapshot.baseline.modified_at,
            }
        )
        if snapshot.in_conflict:
            status = notes_autosave_status_text(
                "conflict", word_count=self._note_word_count(snapshot.body)
            )
            if snapshot.status_message != "Conflict — review the choices below.":
                status = f"{status} · {snapshot.status_message}"
        else:
            status = snapshot.status_message
        meta_line = baseline_state.meta_line
        if status:
            meta_line = f"{meta_line} · {status}" if meta_line else status
        return LibraryNoteEditorState(
            note_id=snapshot.note_id,
            title=snapshot.title,
            content=snapshot.body,
            keywords_text=snapshot.keywords_text,
            version=snapshot.version,
            meta_line=meta_line,
            has_note=True,
        )
    def _library_note_is_pending_blank(self) -> bool:
        """Whether the open note is still the untouched blank-GC candidate.

        Mirrors the condition ``_apply_library_note_presentation_state``
        already uses for ``title_placeholder_only`` -- a note this fresh
        was created (persisted) as a create-flow side effect, not because
        the user asked to keep anything, and gets silently deleted again if
        abandoned untouched (``_gc_pending_blank_note``). "Saved" is
        technically true and practically dishonest here: nothing the user
        typed is safe, because nothing has been typed yet.
        """
        return bool(
            self._library_note_pending_blank_gc_id
            and self._library_note_pending_blank_gc_id == self._selected_note_id
        )
    def _library_note_status_line(self) -> str:
        """Return the persistent, text-labeled save state for both regions."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            return "No note open"
        if self._library_note_shortcut_status:
            return self._library_note_shortcut_status
        # task-32133 AC#2: a blank note this fresh reads "Saved" before a
        # single character is typed -- true of the empty seed record, but
        # not of anything the user has asked to keep.
        #
        # task-32358 (critique #10): the row is already committed here --
        # that is what ``_library_note_pending_blank_gc_id`` exists to clean
        # up (LIB-14) -- so "Draft — not saved yet" contradicted the list and
        # the rail count on screen beside it. What is true is that an empty
        # note will not survive being abandoned.
        if self._library_note_is_pending_blank():
            return "Empty note — type to keep it"
        # TASK-34000.10 fix round 1 (M-5): while a field is marked, the next
        # save is refused again by the same rule (only editing that field
        # clears the mark), so the veto's reason stays the status through
        # keys typed elsewhere -- the authority line keeps its height and
        # the hint row under the field does not shift. Fix round 2: checked
        # BEFORE "Saving…" too -- a refused autosave painted that one-row
        # status for a frame and the body moved for it (y 27 -> 26 at
        # 160x45). A conflict still outranks the mark (it clears it).
        if self._notes_state.validation_field and not snapshot.in_conflict:
            return self._notes_state.validation_message
        if self._library_note_autosave_state == "saving" or snapshot.saving:
            return "Saving…"
        if snapshot.in_conflict:
            return snapshot.status_message or "Conflict — review the choices below."
        if snapshot.status_message:
            return snapshot.status_message
        return "Unsaved changes" if snapshot.dirty else "Saved"
    def _library_note_presentation_state(self) -> LibraryNotePresentationState:
        """Project the canonical session into presentation-only canvas state."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            raise RuntimeError("A note presentation requires an active session.")
        base = self._library_note_meta_base_state()
        base_meta = "" if base is None else base.meta_line
        word_count = self._note_word_count(snapshot.body)
        # task-32623: match `library_note_chrome_facts`'s thousands
        # separator -- Info and the editor footer share this exact int
        # (see the `word_count=word_count` comment below), so a note over
        # 999 words used to read two different numbers-as-text for the one
        # count ("5,453" in the footer, "5453" in Info).
        word_copy = f"{word_count:,} words" if word_count != 1 else "1 word"
        status_line = self._library_note_status_line()
        metadata_line = " · ".join(part for part in (base_meta, word_copy) if part)
        # task-32642: the word count joins the line and the rows at the same
        # site, from the same ``word_copy`` -- see the class docstring on
        # ``LibraryNoteEditorState.properties``.
        properties = (
            *(base.properties if base is not None else ()),
            ("Words", word_copy),
        )
        operation = self._library_notes_operation_for_active_region()
        # A standing mark counts as vetoed for the same reason (M-5).
        vetoed = self._library_note_autosave_state == "validation" or bool(
            self._notes_state.validation_field
        )
        from .library_note_autosave import autosave_is_scheduled  # noqa: PLC0415 -- lazy: keeps the autosave policy module off the preimport census

        status_channels = resolve_database_note_status_channels(
            conflict=snapshot.in_conflict,
            read_only=self._library_notes_select_mode,
            save_failed=self._library_note_autosave_state in {"error", "validation"},
            saving=snapshot.saving or self._library_note_autosave_state == "saving",
            dirty=snapshot.dirty,
        )
        if self._library_note_shortcut_status:
            status_channels = dataclasses.replace(
                status_channels,
                content_recovery=status_line,
                safe_next_action=None,
            )
        elif (
            snapshot.in_conflict
            or self._library_note_autosave_state in {"error", "validation"}
            or self._library_note_is_pending_blank()
        ):
            status_channels = dataclasses.replace(
                status_channels,
                content_recovery=status_line,
                # TASK-34000.10 fix round 1 (M-4): while a veto stands the
                # authority line names the fix; a second "Next: Retry Save."
                # on the meta row contradicted it. One instruction.
                safe_next_action=None if vetoed else status_channels.safe_next_action,
            )
        return LibraryNotePresentationState(
            snapshot=snapshot,
            metadata_line=metadata_line,
            properties=properties,
            # task-32143: the same count the meta line above is built from,
            # carried as a number so the editor chrome strip needs no scan
            # and no database read of its own.
            word_count=word_count,
            status_line=status_line,
            region="context" if self._library_note_context else "editor",
            presentation="preview" if self._library_note_preview else "edit",
            compact=self._library_notes_compact,
            validation=vetoed,
            # TASK-34000.10 (N-07): the vetoed field and the coordinator's own
            # reason, for the mark and the hint under the field. Not gated on
            # ``vetoed`` (fix round 1, M-5): a key typed into another field
            # sets ``autosave_state`` idle, and the hint row must stay put;
            # the state clears the mark when the vetoed field itself changes.
            validation_field=self._notes_state.validation_field,
            validation_message=self._notes_state.validation_message,
            autosave_scheduled=autosave_is_scheduled(self._notes_state, snapshot),
            conflict=snapshot.in_conflict,
            conflict_running=self._library_note_session.conflict_resolution_running,
            confirming_delete=self._library_note_confirming_delete,
            destructive_running=self._library_note_session.destructive_running,
            discard_new_note=(
                self._library_note_session.untouched_create_token is not None
            ),
            transfer_status=operation.status_line if operation is not None else "",
            transfer_running=bool(operation and operation.running),
            transfer_origin=operation.origin_control if operation is not None else "",
            bulk_read_only=self._library_notes_select_mode,
            bulk_included=self._library_notes_row_selection.is_selected(
                snapshot.note_id
            ),
            status_channels=status_channels,
            backlinks=self._library_notes_backlinks,
            backlinks_status=self._library_notes_backlinks_status,
            link_origin=self._notes_state.link_origin,  # TASK-34000.28 N-21
            # TASK-34000.11: computed only while Preview is shown (the same
            # gate the preview source uses); the editor never scans for it.
            note_links=self._library_note_preview_links(),
            # task-32640: resolved live by ``_load_library_note_location``.
            location_path=self._library_note_location[0],
            location_written=self._library_note_location[1],
            location_attention=self._library_note_location[2],
            # task-32548: resolved by ``_library_notes_canvas_kwargs`` from
            # the same projection the list rows are drawn from.
            title_suffix=self._notes_state.open_note_title_suffix,
        )
    def _library_notes_active_region(
        self,
    ) -> Literal["navigator", "editor", "context", ""]:
        """Return the currently visible Notes operation-status region."""
        if self._file_notes_active():
            # TASK-34000.30 (follow-up a): Folder files keeps the Database
            # shell mounted and hidden with its view untouched (#3743), so no
            # Notes status region is on screen -- a transfer finishing here
            # must neither paint nor return focus into the hidden pane.
            return ""
        if (
            self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            and self._library_notes_view == "editor"
        ):
            return "context" if self._library_note_context else "editor"
        if (
            self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            and self._library_notes_view == "list"
        ):
            return "navigator"
        return ""
    def _library_notes_operation_for_active_region(
        self,
    ) -> LibraryNotesOperationState | None:
        operation = self._library_notes_operation
        if operation is None or operation.region != self._library_notes_active_region():
            return None
        return operation
    def _library_note_import_execution_active(self) -> bool:
        """Return whether reviewed import currently owns Notes mutations."""
        controller = getattr(self, "_library_note_import_controller", None)
        snapshot = getattr(controller, "snapshot", None)
        return getattr(snapshot, "phase", None) is NoteImportPhase.IMPORTING
    def _library_notes_mutation_fenced(self) -> bool:
        """Keep Database Notes single-writer while reviewed import executes."""
        return bool(
            getattr(self, "_library_notes_mutation_in_flight", False)
            or self._library_note_import_execution_active()
        )
    def _library_notes_writer_held(self) -> bool:
        """Whether a Notes mutation holds the single-writer interlock, alone.

        TASK-34000.29 (final review I-2). The Trash's READS -- the opener,
        Previous, Next and Retry -- wait behind this and nothing else: a
        running import fences every WRITE (``_library_notes_mutation_fenced``)
        but releases nothing for a read, so a page press queued behind it
        stayed silent until the import ended (and the stale owed role then
        fired on an unrelated release). A read behind a running Restore is
        still queued for that Restore's release, which runs it once.
        """
        return bool(getattr(self, "_library_notes_mutation_in_flight", False))
    def _release_library_notes_mutation(self) -> None:
        """Release the Notes single-writer interlock (ruling T7-f).

        THE one release (final review I-3): every site goes through this
        body -- the controller's claim sites, the screen's class-forwarded
        copy (``LibraryScreen._release_library_notes_mutation``), the bulk
        workers' ``finally`` and the import's settle path. A visit reload
        the interlock held back runs here, once, now that no mutation can
        land under it; so does a Trash page read a press queued under a
        Restore; and the Trash's busy reason clears. Class-forwarded at every
        release site (``LibraryNotesController._release_library_notes_mutation
        (self)``): the delete/undo orchestration tests run those methods on
        a fake that carries a notes state and no controller, so the flag is
        cleared through the state object every receiver shares.
        """
        self._notes_state.mutation_in_flight = False
        LibraryNotesController._run_owed_library_notes_tree_reload(self)
        LibraryNotesController._run_owed_library_notes_trash_reload(self)
        LibraryNotesController._clear_library_notes_trash_busy(self)
    def _run_owed_library_notes_tree_reload(self) -> None:
        """Run the full tree reload a held-back visit refresh still owes.

        TASK-34000.30 (follow-up b): the debt is kept, never dropped, while
        the reload cannot run here -- Folder files owns the canvas, another
        rail row is selected or the screen is not mounted. Returning to
        Library notes pays it (``LibraryScreen._return_to_library_database_
        notes``); any full reload clears it.
        """
        if not getattr(self, "_tree_reload_owed", False):
            return
        if self._library_notes_mutation_fenced():
            return
        if not (
            self.is_mounted
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            and self._notes_state.source == LIBRARY_NOTES_SOURCE_DATABASE
        ):
            return
        self._tree_reload_owed = False
        self._request_library_notes_tree_initial_load()
    def _settle_library_database_notes_return(
        self, schedule: Callable[..., Any]
    ) -> None:
        """Bring the Database pane current on the way back from Folder files.

        Task 2's review (Minor 2): while Folder files is shown no Notes status
        region is active, so an editor re-sync there paints the hidden pane
        without a running transfer's "Export…" and with its sibling buttons
        enabled -- the operation state is applied again now that its region
        is back. TASK-34000.30 (follow-up b): a tree reload owed while Folder
        files had the canvas is paid too, queued with ``schedule`` -- the one
        the caller restores its browse receipt with -- so it runs after that
        restore. Run first, its canvas sync captured focus while it was still
        on nothing, replayed the navigator's fallback (the filter), and that
        landing voided the receipt's restore guard: the user's note row was
        lost (measured, 160x45).

        Task 3 review Minor 1: only a token whose region is back on screen is
        re-applied. A running export's token keeps its claim after the user
        leaves the note for the list, and there the apply is a Notes canvas
        sync that captured focus while it was on nothing and replayed the
        filter ahead of the receipt, voiding it (measured).

        Args:
            schedule: ``call_later`` after a retained switch, else
                ``call_after_refresh`` -- the receipt's own scheduler.
        """
        if self._library_notes_operation_for_active_region() is not None:
            self._apply_library_notes_operation_state()
        if getattr(self, "_tree_reload_owed", False):
            schedule(self._run_owed_library_notes_tree_reload)
    def _run_owed_library_notes_trash_reload(self) -> None:
        """Run the Trash page read a press made under the interlock (T8-d)."""
        role = getattr(self, "_trash_reload_owed", "")
        if not role or LibraryNotesController._library_notes_writer_held(self):
            return
        self._trash_reload_owed = ""
        self._refresh_library_notes_trash(focus_role=role)
    def _library_notes_operation_is_current_and_active(
        self, operation: LibraryNotesOperationState
    ) -> bool:
        """Return whether a running token still owns the visible region."""
        current = self._library_notes_operation
        return bool(
            current is not None
            and current.running
            and current.token == operation.token
            and current.kind == operation.kind
            and current.region == self._library_notes_active_region()
        )
    def _apply_library_notes_operation_state(self) -> None:
        """Synchronize the one active Notes operation status surface."""
        if not self.is_mounted:
            return
        if self._library_notes_active_region() == "navigator":
            _sync_library_canvas(self, "notes")
            return
        if self._library_notes_active_region() in {"editor", "context"}:
            try:
                canvas = self.query_one("#library-note-work-pane", LibraryNoteWorkPane)
            except (NoMatches, QueryError):
                return
            if canvas.mode != "editor":
                self.call_after_refresh(self._apply_library_notes_operation_state)
                return
            self._apply_library_note_presentation_state()
    def _begin_library_notes_operation(
        self, kind: Literal["import", "export", "copy", "console"]
    ) -> LibraryNotesOperationState | None:
        """Claim one typed transfer token before invoking an external seam."""
        if self._library_notes_mutation_fenced():
            return None
        current = self._library_notes_operation
        if current is not None and current.running:
            return None
        region = self._library_notes_active_region()
        if region not in {"navigator", "editor", "context"}:
            return None
        if kind not in {"import", "export", "copy", "console"}:
            return None
        self._library_notes_notice = ""
        self._library_notes_operation_counter += 1
        operation = LibraryNotesOperationState(
            kind=kind,
            token=self._library_notes_operation_counter,
            phase="running",
            region=region,
            # Read before the apply below disables it (TASK-34000.29 N-12).
            origin_control=getattr(self.focused, "id", "") or "",
        )
        self._library_notes_operation = operation
        self._apply_library_notes_operation_state()
        return operation
    def _move_library_notes_operation(
        self,
        token: int,
        region: Literal["navigator", "editor", "context"],
    ) -> bool:
        """Move a current operation to the region its success opened."""
        operation = self._library_notes_operation
        if (
            operation is None
            or operation.token != token
            or region not in {"navigator", "editor", "context"}
        ):
            return False
        self._library_notes_operation = dataclasses.replace(operation, region=region)
        return True
    def _finish_library_notes_operation(
        self,
        operation: LibraryNotesOperationState,
        *,
        success: bool,
        completion_next_action: str = "",
        failure_next_action: str = "try again",
        failure_line: str = "",
    ) -> bool:
        """Terminalize the current token and render only in its active region."""
        current = self._library_notes_operation
        active_region = self._library_notes_active_region()
        if (
            current is None
            or current.token != operation.token
            or current.kind != operation.kind
        ):
            return False
        terminal = dataclasses.replace(
            current,
            phase="complete" if success else "failed",
            completion_next_action=completion_next_action,
            failure_next_action=failure_next_action,
            failure_line=failure_line,
        )
        if current.region != active_region:
            # The side effect belongs to the matching token, but its former
            # status surface is no longer visible. Release the global claim
            # without leaking completion copy into the user's new region.
            self._library_notes_operation = None
            return False
        self._library_notes_operation = terminal
        self._apply_library_notes_operation_state()
        self._return_focus_to_library_notes_operation_origin(current)
        return True
    def _cancel_library_notes_operation(
        self, operation: LibraryNotesOperationState
    ) -> bool:
        """End the current token as the user's own cancel, not a failure.

        TASK-34000.29 (N-12): a dismissed export dialog was finished as a
        failure, so "Export failed — choose another destination and try
        again." painted beside the "cancelled" toast. Clearing the token
        leaves no operation status: the status line falls back to the
        note's own saved state, and focus returns to the control that
        started the operation, as after a finish.

        Args:
            operation: The token the caller claimed.

        Returns:
            Whether the token was current and its region still on screen.
        """
        current = self._library_notes_operation
        if (
            current is None
            or current.token != operation.token
            or current.kind != operation.kind
        ):
            return False
        self._library_notes_operation = None
        if current.region != self._library_notes_active_region():
            return False
        self._apply_library_notes_operation_state()
        self._return_focus_to_library_notes_operation_origin(current)
        return True
    def _return_focus_to_library_notes_operation_origin(
        self, operation: LibraryNotesOperationState, *, deferred: bool = False
    ) -> None:
        """Focus -- never press -- the control that started ``operation``.

        TASK-34000.29 (N-12). Called right after the apply that re-enabled
        it, and synchronously: a canvas sync captured in between would
        replay the stop Textual moved focus to when the control was disabled
        (Delete, in Info) over a deferred restore. A control the apply has
        not re-enabled yet (a deferred apply) gets one retry after the
        refresh, still in the operation's region and marked programmatic.
        A backstop since the origin stays enabled while its transfer runs
        (TASK-34000.29 fix round 1, A).

        PR #3423 review m-3: it moves focus only while focus is on nothing,
        on Textual's reset landing (``_is_framework_focus_landing``), or
        still on the origin. The export's write runs in a worker, so its
        finish lands after the user may have moved on -- into Info's
        keywords field, say -- and in Info nothing captures or replays that
        move (the apply patches in place): the return took focus from them.
        """
        if not operation.origin_control:
            return
        if deferred and operation.region != self._library_notes_active_region():
            return
        try:
            target = self.query_one(f"#{operation.origin_control}", Widget)
        except (NoMatches, QueryError):
            return
        focused = self.focused
        if focused is target:
            return
        if not _is_framework_focus_landing(self, focused):
            # The user's own move since the operation began wins.
            return
        if not target.focusable:
            if not deferred:
                self.call_after_refresh(
                    self._return_focus_to_library_notes_operation_origin,
                    operation,
                    deferred=True,
                )
            return
        self._library_notes_programmatic_focus_target = target
        self.set_focus(target, scroll_visible=False)
    def _apply_library_note_presentation_state(self) -> None:
        """Synchronize the mounted canvas without changing its composition."""
        if not self.is_mounted or self._library_note_session.snapshot is None:
            return
        try:
            canvas = self.query_one("#library-note-work-pane", LibraryNoteWorkPane)
        except (NoMatches, QueryError):
            return
        canvas.title_placeholder_only = self._library_note_is_pending_blank()
        self._library_note_presentation_syncing = True
        try:
            canvas.apply_session_state(self._library_note_presentation_state())
        finally:
            self._library_note_presentation_syncing = False

        self._apply_library_notes_stage_visibility()
        self._apply_library_notes_footer_context()
    def _library_notes_focus_region(
        self,
    ) -> Literal[
        "",
        "navigator",
        "editor",
        "preview",
        "context",
        "create",
        "lasting_add",
        "lasting_roots",
        "import",
        "trash",
    ]:
        """Return the semantic Notes region currently presented by the host."""
        if self._library_selected_row_id == LIBRARY_ROW_CREATE_NOTE:
            return "create"
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_NOTES:
            return ""
        if self._library_notes_view in {"lasting_add", "lasting_roots"}:
            return self._library_notes_view
        if self._library_notes_view == "import":
            return "import"
        if self._library_notes_view == "trash":
            return "trash"
        if self._library_notes_view == "list":
            return "navigator"
        if self._library_note_context:
            return "context"
        if self._library_note_preview:
            return "preview"
        return "editor"
    @staticmethod
    def _library_notes_widget_is_within(widget: Widget, ancestor: Widget) -> bool:
        """Return whether ``widget`` belongs to ``ancestor``'s live subtree."""
        return ancestor in widget.ancestors_with_self
    def _library_notes_authority_root(
        self, authority: Literal["database", "files"]
    ) -> Widget | None:
        """Resolve one retained Notes authority's mounted subtree."""
        if authority == "files":
            workspace = self._library_file_notes_workspace
            return (
                workspace if workspace is not None and workspace.is_attached else None
            )
        try:
            return self.query_one(
                ".library-notes-route", LibraryAdaptiveReaderShell
            )
        except (NoMatches, QueryError):
            return None
    def _remember_library_notes_authority_focus(self, focused: Widget | None) -> None:
        """Remember a reachable descendant without treating source chrome as work."""
        if focused is None or focused.id in {
            "library-notes-source-database",
            "library-notes-source-files",
            "library-notes-task-return",
        }:
            return
        for authority in ("database", "files"):
            root = self._library_notes_authority_root(authority)
            if root is not None and self._library_notes_widget_is_within(focused, root):
                self._library_notes_authority_focus[authority] = focused
                return
    def _evacuate_library_notes_authority_focus(
        self, authority: Literal["database", "files"]
    ) -> None:
        """Capture the outgoing authority and clear focus before hiding it."""
        focused = self.focused
        root = self._library_notes_authority_root(authority)
        if (
            focused is not None
            and root is not None
            and self._library_notes_widget_is_within(focused, root)
        ):
            self._library_notes_authority_focus[authority] = focused
        self.set_focus(None)
    def _restore_library_notes_authority_focus(
        self, authority: Literal["database", "files"]
    ) -> bool:
        """Restore the destination's reachable focus or its honest first target."""
        target = self._library_notes_authority_focus[authority]
        if target is not None and (
            not target.is_attached
            or not target.visible
            or target not in self.focus_chain
        ):
            target = None
        if target is None:
            if authority == "files":
                # TASK-41601: the Files search box when its pane is open,
                # else Change… on the folder row. TASK-34000.30 (N-37):
                # before a folder is linked, the empty state's Choose
                # folder…; the folder row's control last.
                workspace = self._library_file_notes_workspace
                linked = workspace is not None and workspace.root is not None
                selectors = (
                    ("#file-notes-search",) if linked else ("#file-notes-empty-choose",)
                )
                selectors += ("#file-notes-choose-root",)
            else:
                selectors = (
                    ("#library-note-body",) if self._library_notes_view == "editor" else ()
                )
            for selector in selectors:
                try:
                    candidate = self.query_one(selector, Widget)
                except (NoMatches, QueryError):
                    continue
                if candidate.visible and candidate in self.focus_chain:
                    target = candidate
                    break
        if target is None:
            return False
        if self.focused is not target:
            self._library_notes_programmatic_focus_target = target
        self.set_focus(target, scroll_visible=False)
        return True
    def _library_notes_focus_stage(
        self, focused: Widget | None
    ) -> Literal["rail", "notes"]:
        """Map a live focused widget to the portable Library stage."""
        if focused is None:
            return self._library_notes_stage
        rail = self._active_library_rail()
        if rail is not None and self._library_notes_widget_is_within(focused, rail):
            return "rail"
        canvas = self._library_layout_ref("#library-canvas")
        if canvas is not None and self._library_notes_widget_is_within(focused, canvas):
            return "notes"
        work_pane = self._library_compose_scoped_ref("#library-note-work-pane")
        if work_pane is not None and self._library_notes_widget_is_within(
            focused, work_pane
        ):
            return "notes"
        return self._library_notes_stage
    def _library_notes_scroll_owner(self, region: str) -> Widget | None:
        """Resolve the one named scroll/content owner for a Notes region."""
        selector = {
            "rail": "#library-rail",
            "navigator": "#library-notes-list",
            "editor": "#library-note-body",
            "preview": "#library-note-preview-region",
            "context": "#library-note-context-region",
            "create": "#library-notes-create-viewport",
            "lasting_add": "#notes-sync-body",
            "lasting_roots": "#notes-sync-roots-body",
            "import": "#library-note-import-canvas",
            # TASK-34000.29 fix round 1 (review R0 m-6): the Trash list
            # scrolls now, so a reload of the SAME page keeps its offset like
            # every other region (a page change does not; see below).
            "trash": "#library-notes-trash-list",
        }.get(region)
        if selector is None:
            return None
        # TASK-23025: positive ref cache -- a mounted owner is one attribute
        # read; absence still costs one walk, so callers should not probe
        # regions their route cannot mount (see the observer installer).
        owner = self._library_layout_ref(selector)
        if region == "trash" and owner is not None:
            # Review R1 N-1 (ruling T8-h): the list's offset belongs to the
            # page it shows. A sync that paints ANOTHER page (Previous, Next,
            # a clamp) finds no owner, so it captures no offset and its
            # replay scrolls the landed control into view instead -- in either
            # direction. Replaying the old page's offset hid the focused Next
            # below the fold after Previous back to a full page (100x30).
            trash = self._library_notes_trash
            if trash is None or getattr(owner, "trash_page", None) != trash.page:
                return None
            # Ruling T8-j (review R3-1): nor while a read's landing settles.
            # A sync captured after the landing but before the next refresh
            # read the new list at offset 0 (layout pending) and re-applied it
            # AFTER the keep-in-view, hiding the focused Next again. With no
            # offset, its replay scrolls the focused control in -- either order.
            settling = getattr(self, "_trash_landing_settling", "")
            if settling and settling == getattr(self, "_trash_focus_role", ""):
                return None
        return owner
    def _capture_library_notes_recompose_state(
        self,
    ) -> _LibraryNotesRecomposeCapture | None:
        """Capture coordinator identity and transient presentation, never draft text."""
        if not self.is_mounted or not self._library_notes_workflow_active():
            return None
        snapshot = self._library_note_session.snapshot
        return _LibraryNotesRecomposeCapture(
            focus=self._capture_library_notes_focus_identity(stage_from_focus=True),
            recompose_generation=self._library_notes_recompose_generation,
            scroll_generation=self._library_notes_scroll_intent_generation,
            focus_generation=self._library_notes_focus_intent_generation,
            session_generation=(
                snapshot.session_generation if snapshot is not None else None
            ),
            draft_revision=(snapshot.draft_revision if snapshot is not None else None),
            preview=self._library_note_preview,
            context=self._library_note_context,
            confirming_delete=self._library_note_confirming_delete,
        )
    def _commit_library_note_widgets_before_recompose(self) -> None:
        """Move queued editor values into the canonical coordinator before teardown."""
        if (
            not self.is_mounted
            or not self._library_note_editor_armed
            or self._library_note_presentation_syncing
            or self._library_notes_focus_region()
            not in {"editor", "preview", "context"}
            or self._library_note_session.snapshot is None
        ):
            return
        try:
            title = self.query_one("#library-note-title", Input).value
            body = self.query_one("#library-note-body", TextArea).text
            keywords_selector = (
                "#library-note-context-keywords"
                if self._library_note_context
                else "#library-note-keywords"
            )
            keywords_text = self.query_one(keywords_selector, Input).value
        except (NoMatches, QueryError):
            return
        if self._library_note_session.mutate(
            title=title,
            body=body,
            keywords_text=keywords_text,
        ):
            self._library_note_shortcut_status = ""
            self._schedule_library_note_autosave()

    def _library_notes_role_target(
        self, identity: LibraryNotesFocusIdentity
    ) -> Widget | None:
        """Resolve one portable semantic role against the current widget tree."""
        role = identity.semantic_role
        selector = {
            "filter": "#library-notes-filter",
            "new-note": "#library-notes-new",
            "select-toggle": "#library-notes-select-toggle",
            "select-all": "#library-notes-select-all",  # TASK-39130
            "select-clear": "#library-notes-select-clear",
            "title": "#library-note-title",
            "body": "#library-note-body",
            "preview-body": "#library-note-preview-region",
            "context": "#library-note-context-region",
            "save": "#library-note-save",
            "load-retry": "#library-note-load-retry",
            "conflict-callout": "#library-note-conflict-copy",
            "delete-cancel": "#library-note-delete-cancel",
            "delete-undo": "#library-notes-delete-undo",  # TASK-32539
            "delete-dismiss": "#library-notes-delete-receipt-dismiss",
            "lasting-display-name": "#notes-sync-display-name",
            "lasting-folder-choose": "#notes-sync-folder-choose",
            "lasting-check": "#notes-sync-check",
            "lasting-roots-back": "#notes-sync-roots-back",
            "lasting-receipts-retry": "#notes-sync-receipts-retry",  # TASK-34000.30
            "import-body": "#note-import-body",
            "import-add-source": "#note-import-add-source",
            "import-destination": "#note-import-destination",
            "import-check": "#note-import-check",
            "import-execute": "#note-import-import",
            "import-cancel": "#note-import-cancel",
            "import-retry": "#note-import-retry",
            "import-back": "#library-notes-import-back",
            "create-template:blank": "#library-notes-create-blank",
            "sort": "#library-notes-sort",  # TASK-34000.28 N-30
            "notice-refresh": "#library-notes-notice-refresh",  # TASK-34000.28
            "link-back": "#library-note-link-back",  # TASK-34000.28 N-21
            "use-in-console": "#library-note-use-in-console",  # TASK-34000.29
            # TASK-34000.29 (N-14): see the matching rows in
            # ``_library_notes_semantic_role``; Select all and Clear are the
            # TASK-39130 rows above.
            "select-actions": "#library-notes-select-actions",
        }.get(role)
        if role.startswith("trash-"):
            # TASK-34000.29 (N-29, ruling T8-d): a Trash role names where focus
            # BELONGS once the page it was captured on has changed, not one
            # fixed widget -- see ``_library_notes_trash_focus_target``.
            return self._library_notes_trash_focus_target(role)
        if role.startswith("context-action:"):
            selector = f"#{role.removeprefix('context-action:')}"
        elif role.startswith("select-action-choice:"):
            try:
                return self.query_one(
                    "#library-notes-select-action-"
                    f"{role.removeprefix('select-action-choice:')}",
                    Widget,
                )
            except (NoMatches, QueryError):
                # The chooser closes on a pick or Escape; its opener is where
                # a choice's focus belongs once it is gone (the Sort pair).
                selector = "#library-notes-select-actions"
        elif role.startswith("sort-choice:"):
            try:
                return self.query_one(
                    f"#library-notes-sort-{role.removeprefix('sort-choice:')}",
                    Widget,
                )
            except (NoMatches, QueryError):
                # TASK-34000.28 (N-30): the strip closes on choose/Escape, so
                # a slice page that landed while a choice still had focus
                # replays a vanished choice. Focus its opener. The live walk
                # moved focus to the filter after selecting Oldest (capture 07).
                selector = "#library-notes-sort"
        elif role.startswith("sync-direction:"):
            selector = f"#notes-sync-direction-{role.removeprefix('sync-direction:').replace('_', '-')}"
        elif role.startswith("region-back:"):
            selector = {
                "context": "#library-note-context-back",
                "create": "#library-notes-create-back",
                "lasting_add": "#notes-sync-back",
                "lasting_roots": "#notes-sync-roots-back",
            }.get(role.removeprefix("region-back:"), "#library-note-back")
        elif role.startswith("landing-control:"):
            control_id = role.removeprefix("landing-control:")
            if control_id:
                selector = f"#{control_id}"
        elif role.startswith(("file-notes:", "notes-items:")):
            scope, widget_id = role.split(":", 1)
            root = (
                self._library_file_notes_workspace
                if scope == "file-notes"
                else self._library_layout_ref("#library-notes-canvas")
            )
            if root is None or not widget_id:
                return None
            try:
                return root.query_one(f"#{widget_id}", Widget)
            except (NoMatches, QueryError):
                return None
        elif role.startswith(("media-row:", "media-preview-open:")):
            media_id = role.split(":", 1)[1]
            if (
                role.startswith("media-preview-open:")
                and not self._library_notes_compact
            ):
                try:
                    return self.query_one("#library-media-open-viewer", Widget)
                except (NoMatches, QueryError):
                    return None
            for row in self.query(".library-media-row"):
                if str(getattr(row, "media_id", "") or "") == media_id:
                    return row
            return None
        if selector is not None:
            try:
                return self.query_one(selector, Widget)
            except (NoMatches, QueryError):
                return None

        if role.startswith("library-row:"):
            row_id = role.removeprefix("library-row:")
            for row in self.query(".library-rail-row"):
                if str(getattr(row, "row_id", "") or "") == row_id:
                    return row
        elif role.startswith("note-placement:"):
            placement_id = role.removeprefix("note-placement:")
            for row in self.query(".library-notes-row"):
                if str(getattr(row, "placement_id", "") or "") == placement_id:
                    return row
        elif role.startswith("folder-placement:"):
            placement_id = role.removeprefix("folder-placement:")
            for row in self.query(".library-notes-folder-row"):
                if str(getattr(row, "placement_id", "") or "") == placement_id:
                    return row
        elif role.startswith("tree-pager:"):
            pager_id = role.removeprefix("tree-pager:")
            for pager in self.query(".library-notes-tree-pager"):
                if pager.id == pager_id:
                    return pager
        elif role.startswith("note-row:"):
            note_id = role.removeprefix("note-row:")
            for row in self.query(".library-notes-row"):
                if str(getattr(row, "note_id", "") or "") == note_id:
                    return row
        elif role.startswith("create-template:"):
            template_key = role.removeprefix("create-template:")
            for row in self.query(".library-notes-template-row"):
                if str(getattr(row, "template_key", "") or "") == template_key:
                    return row
        return None
    def _library_notes_trash_focus_target(self, role: str) -> Widget | None:
        """Resolve a Trash view role against the page now mounted (T8-d).

        - ``trash-previous``/``trash-next``: the pressed control, else the
          other pager control when the pressed one is now disabled (Next on
          the last page) -- a disabled button cannot take focus, and Textual
          would otherwise reset it to a pane grip;
        - ``trash-restore:<i>``: the Restore at index ``i``, clamped to the
          last row, so a Restore leaves focus on the row that took its place;
        - ``trash-back``: Back.

        Whatever has no target falls to the first row, then to Back (the one
        control an empty Trash still has).

        Args:
            role: A ``trash-`` semantic role.

        Returns:
            The control focus belongs on, or ``None`` outside the Trash view.
        """
        pager_order = {
            "trash-previous": (
                "#library-notes-trash-previous",
                "#library-notes-trash-next",
            ),
            "trash-next": (
                "#library-notes-trash-next",
                "#library-notes-trash-previous",
            ),
        }.get(role, ())
        for selector in pager_order:
            for button in self.query(selector).results(Button):
                if not button.disabled:
                    return button
        if role == "trash-back":
            for back in self.query("#library-notes-trash-back").results(Button):
                return back
        if role == "trash-retry":
            for retry in self.query("#library-notes-trash-retry").results(Button):
                return retry
        selector = (
            ".library-notes-trash-delete" if getattr(getattr(self, "_library_notes_trash", None), "enrolled_server", False)
            else ".library-notes-trash-restore"
        )
        rows = list(self.query(selector).results(Button))
        if rows:
            index = 0
            if role.startswith("trash-restore:"):
                try:
                    index = int(role.removeprefix("trash-restore:"))
                except ValueError:
                    index = 0
            return rows[min(max(index, 0), len(rows) - 1)]
        # No rows: a failed read's Retry before Back (review R1 N-2).
        for retry in self.query("#library-notes-trash-retry").results(Button):
            return retry
        for back in self.query("#library-notes-trash-back").results(Button):
            return back
        return None
    def _library_notes_fallback_focus_target(
        self, identity: LibraryNotesFocusIdentity
    ) -> Widget | None:
        """Choose the safest visible focus target when an exact role vanished."""
        if self._library_notes_compact and identity.stage != self._library_notes_stage:
            identity = dataclasses.replace(
                identity,
                stage=self._library_notes_stage,
                semantic_role="",
            )
        if identity.stage == "rail":
            role = f"library-row:{self._library_selected_row_id}"
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role=role)
            )
        region = self._library_notes_focus_region()
        if region == "navigator":
            role = f"note-row:{identity.note_id}" if identity.note_id else "filter"
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role=role)
            ) or self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="filter")
            )
        if region == "context":
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="context")
            )
        if region == "preview":
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="preview-body")
            )
        if region == "editor":
            snapshot = self._library_note_session.snapshot
            role = "body"
            if self._library_note_load_state == "failed":
                role = "load-retry"
            elif snapshot is not None and snapshot.in_conflict:
                role = "conflict-callout"
            elif self._library_note_confirming_delete:
                role = "delete-cancel"
            elif self._library_note_session.untouched_create_token is not None:
                role = "title"
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role=role)
            )
        if region == "create":
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="create-template:blank")
            )
        if region == "trash":
            return self._library_notes_trash_focus_target(
                getattr(self, "_trash_focus_role", "") or "trash-restore:0"
            )
        if region == "lasting_add":
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="lasting-display-name")
            )
        if region == "lasting_roots":
            return self._library_notes_role_target(
                dataclasses.replace(identity, semantic_role="lasting-roots-back")
            )
        if region == "import":
            phase = self._library_note_import_controller.snapshot.phase
            role = {
                NoteImportPhase.SELECT: "import-add-source",
                NoteImportPhase.DESTINATION: "import-destination",
                NoteImportPhase.CHECKING: "import-cancel",
                NoteImportPhase.REVIEW: "import-execute",
                NoteImportPhase.IMPORTING: "import-body",
                NoteImportPhase.INTERRUPTED: "import-body",
                NoteImportPhase.RECEIPT: "import-retry",
            }[phase]
            return (
                self._library_notes_role_target(
                    dataclasses.replace(identity, semantic_role=role)
                )
                # task-32540 AC#3: the SELECT phase's role above is "Choose a
                # file or folder", which the FOLDER branch of
                # ``_compose_selection`` never composes -- so after "Select
                # folder" the chain fell all the way through to "‹ Notes",
                # several Tab stops PAST the three actions the reader had
                # just been given. The stepper's own scroll owner exists in
                # every phase and sits immediately before them.
                or self._library_notes_role_target(
                    dataclasses.replace(identity, semantic_role="import-body")
                )
                or self._library_notes_role_target(
                    dataclasses.replace(identity, semantic_role="import-back")
                )
            )
        return None
    def _restore_library_notes_focus_identity(
        self,
        identity: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> bool:
        """Restore semantic focus, retaining pending intent until its exact target exists."""
        if not self.is_mounted or not self._library_notes_restore_guard_is_current(
            guard
        ):
            return False
        target = None
        if not (
            self._library_notes_compact and identity.stage != self._library_notes_stage
        ):
            target = self._library_notes_role_target(identity)
        restored_exact_target = target is not None
        if target is None:
            target = self._library_notes_fallback_focus_target(identity)
        if target is None:
            return False
        if identity.semantic_role == "conflict-callout" and isinstance(target, Static):
            target.can_focus = True
        start = identity.body_selection_start
        end = identity.body_selection_end
        if start is not None and end is not None:
            try:
                body = self.query_one("#library-note-body", TextArea)
            except (NoMatches, QueryError):
                pass
            else:
                body.move_cursor(start)
                body.move_cursor(end, select=start != end)
        self._library_notes_restoring_focus = True
        try:
            if self.focused is not target and not (
                self._library_notes_defer_focus_to_app_focus(target)
            ):
                exact_scroll = identity.scroll_offset is not None
                self._library_notes_programmatic_focus_target = target
                self.set_focus(target, scroll_visible=not exact_scroll)
                if not exact_scroll:
                    target.scroll_visible(animate=False, force=True, immediate=True)
            self._restore_library_notes_scroll_offset(identity, guard)
        finally:
            self._library_notes_restoring_focus = False
        if (
            restored_exact_target
            and not self._library_notes_pending_focus_waits_for_snapshot
            and self._library_notes_pending_focus_identity == identity
        ):
            self._library_notes_pending_focus_identity = None
            self._library_notes_pending_focus_generation = None
        return restored_exact_target
    def _library_notes_defer_focus_to_app_focus(self, target: Widget) -> bool:
        """Hand a focus restore made while the TERMINAL is blurred to AppFocus.

        TASK-34000.10 final review (2026-10-22, I-1). Textual clears focus on
        ``AppBlur`` (``App._watch_app_focus(False)``: ``set_focus(None)``,
        remembering the widget in ``app._last_focused_on_app_blur``) and on
        ``AppFocus`` puts it back ONLY while ``screen.focused is None``. A
        blank note's first save can land inside that window: it recomposes
        the canvas, which replaces the Inputs, and this restore -- built
        from an identity captured with nothing focused -- used to land on
        the body fallback. That left ``focused`` set, so AppFocus did
        nothing, and a user who typed keywords, switched away for a few
        seconds and kept typing found the keys in the body.

        While ``app.app_focus`` is False the restore therefore focuses
        nothing (Textual's invariant for a blurred terminal) and instead
        points ``_last_focused_on_app_blur`` at the LIVE instance of the
        widget the user was in -- resolved by id, since the recompose
        replaced it -- so AppFocus lands there. When that widget cannot be
        found (nothing was focused, or its id is gone), ``target`` takes
        the slot, which is where this restore would have put focus anyway.

        Args:
            target: The widget this restore resolved for the identity.

        Returns:
            True when the terminal is blurred and the restore was deferred
            (the caller must not focus); False when the app has focus.
        """
        app = getattr(self, "app", None)
        if app is None or getattr(app, "app_focus", True):
            return False
        previous = getattr(app, "_last_focused_on_app_blur", None)
        # Never hijack another screen's or a modal's own restore slot: when
        # the remembered widget is still mounted on a DIFFERENT screen, defer
        # (do not focus) but leave the slot to its owner. A detached widget
        # (the Input this recompose just replaced) is ours to repoint.
        if previous is not None and getattr(previous, "is_attached", False):
            try:
                foreign = previous.screen is not target.screen
            except Exception:  # noqa: BLE001 - NoScreen while unmounting
                foreign = False
            if foreign:
                return True
        live: Widget | None = None
        previous_id = getattr(previous, "id", None)
        if previous_id:
            try:
                live = self.query_one(f"#{previous_id}", Widget)
            except (NoMatches, QueryError):
                live = None
        app._last_focused_on_app_blur = live if live is not None else target
        return True

    def _restore_library_notes_after_targeted_sync(
        self,
        identity: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Restore portable Notes focus + scroll after a canvas-scoped sync.

        The canvas owns the recompose (task-15457). A late resize repaint
        carries a guard so newer focus or scroll intent wins.

        Args:
            identity: The portable identity captured before the sync.
            guard: The captured resize intent when restoring a resize.
        """
        if guard is not None and (
            not self._library_notes_restore_guard_is_current(guard)
            or self._file_notes_active()
        ):
            return
        # task-32052 AC#1: never replay an identity captured on a DIFFERENT
        # surface. ``_sync_library_canvas``'s own skip only watches the WORK
        # pane's mode, so a list -> create switch slipped through and the
        # navigator identity was replayed over the create canvas (Ctrl+N
        # landed on a notes-tree row, not Blank note).
        if identity.region and identity.region != self._library_notes_focus_region():
            return
        # Focus FIRST and synchronously: the callback runs from the canvas's
        # own ``recompose``, so focus is restored before any frame in which
        # it could be seen sitting outside the canvas. Not while the list
        # entry channel is armed: it owns focus then, as it does for Media
        # (``_restore_library_media_focus``). A resident Notes canvas
        # repainted by a Media -> Notes switch otherwise replayed an identity
        # captured with nothing focused, the filter, over the entry's first
        # row (TASK-41129 review r15lf-rev1).
        # TASK-41600: a reachable control the user last clicked or Tabbed to
        # (a pane grip, the source buttons), even during this repaint, keeps
        # focus; it has no role, so replaying it moved focus to the filter.
        # Textual's reset onto a grip is still restored, and so is a text
        # field: the rail search box is TASK-34000.89's.
        focused = self.focused
        untouched = (
            focused is not None
            and focused is getattr(self._screen, "_library_input_focus", None)
            and focused in self.focus_chain
            and not isinstance(focused, (Input, TextArea))
        )
        if not (
            getattr(self._screen, "_library_pending_list_entry_focus", False)
            or untouched
            # TASK-41601: Folder files hides this canvas; its identity would
            # land on a hidden Database control.
            or self._file_notes_active()
        ):
            self._restore_library_notes_focus_identity(identity, guard)
            # Review r15lf-rev3: name this landing; an entry armed by the
            # sync's own ``then`` must not be revoked by its focus event.
            self._screen._library_entry_restore_landing = self.focused
        # A freshly mounted list has no scroll range until layout. The
        # resize path also watches the owner if that layout arrives later.
        if guard is None:
            self.call_after_refresh(self._restore_library_notes_scroll_offset, identity)
        else:
            self.call_after_refresh(
                self._restore_library_notes_scroll_after_layout, identity, guard
            )

    def _restore_library_notes_scroll_offset(
        self,
        identity: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> Widget | None:
        """Apply the owner's offset without moving focus; the owner if it clamped."""
        if not self._library_notes_restore_guard_is_current(guard):
            return None
        owner_region = "rail" if identity.stage == "rail" else identity.region
        owner = self._library_notes_scroll_owner(owner_region)
        if identity.semantic_role.startswith(("media-row:", "media-preview-open:")):
            try:
                owner = self.query_one("#library-media-row-scroll", Widget)
            except (NoMatches, QueryError):
                owner = None
        if owner is None or identity.scroll_offset is None:
            return None
        x, y = identity.scroll_offset
        owner.scroll_to(x=x, y=y, animate=False, force=True, immediate=True)
        held = (round(owner.scroll_x), round(owner.scroll_y)) == (x, y)
        return None if held else owner
    def _release_library_notes_focus_after_snapshot(self) -> None:
        """Complete a Back focus handoff after its source refresh settles."""
        if (
            self._library_notes_pending_focus_generation
            != self._library_notes_navigation_generation
        ):
            self._library_notes_pending_focus_identity = None
            self._library_notes_pending_focus_waits_for_snapshot = False
            self._library_notes_pending_focus_generation = None
            return
        identity = self._library_notes_pending_focus_identity
        self._library_notes_pending_focus_waits_for_snapshot = False
        if identity is not None:
            self._restore_library_notes_focus_identity(identity)
    def _library_note_session_is_unsafe(self) -> bool:
        """Return whether rail focus must not hide the active note session."""
        snapshot = self._library_note_session.snapshot
        return bool(
            self._library_note_load_state == "failed"
            or self._library_note_confirming_delete
            or self._library_note_session.destructive_running
            or self._library_note_session.destructive_admission is not None
            or (
                snapshot is not None
                and (
                    snapshot.dirty
                    or snapshot.saving
                    or snapshot.in_conflict
                    or self._library_note_autosave_state
                    in {"saving", "error", "validation", "conflict"}
                    or self._library_note_session.conflict_resolution_running
                )
            )
        )
    def _compact_library_notes_stage(
        self, identity: LibraryNotesFocusIdentity
    ) -> Literal["rail", "notes"]:
        """Resolve compact stage precedence without consulting layout children."""
        if self._library_note_session_is_unsafe():
            return "notes"
        if self._library_notes_explicit_stage_intent:
            return "notes"
        if identity.stage == "rail":
            return "rail"
        if (
            identity.stage == "notes"
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
        ):
            return "notes"
        if identity.stage == "notes" and self._library_notes_compact_workflow_active():
            return "notes"
        if self._library_notes_focus_region() in {
            "editor",
            "preview",
            "context",
            "create",
            "lasting_add",
            "lasting_roots",
        }:
            return "notes"
        return "rail"
    def _apply_library_notes_stage_legs(self) -> None:
        """Apply compact classes and mutually exclusive mounted stage visibility."""
        if not self.is_mounted:
            return
        try:
            shell = self.query_one("#library-shell-grid", Widget)
            rail = self.query_one("#library-rail", LibraryRail)
            canvas = self.query_one("#library-canvas", Widget)
        except (NoMatches, QueryError):
            return
        rail_handles = self.query("#library-rail-handle")
        rail_handle = rail_handles.first(Widget) if rail_handles else None
        adaptive_reader = bool(
            self.query(
                ".library-media-route, "
                "#library-collections-reader-shell, "
                "#library-conversations-reader-shell, "
                ".library-notes-route, "
                "#library-prompts-reader-shell, "
                "#library-skills-reader-shell"
            )
        )
        adaptive_notes = bool(self.query(".library-notes-route"))
        adaptive_media = bool(self.query(".library-media-route"))
        # Only the grid and canvas host participate in compact CSS selectors;
        # tagging the rail and inner Notes canvas forced two needless global
        # stylesheet matches on every breakpoint crossing. Apply these before
        # the emergency stage can return so a just-recomposed ordinary route
        # cannot retain wide padding/borders at the narrow stage. Adaptive
        # readers share only the shell box-model contract; their internal pane
        # geometry must not inherit the legacy Notes/Media compact selectors.
        legacy_compact = self._library_notes_compact and (
            not adaptive_reader or adaptive_notes
        )
        compact_widgets = (canvas,) if adaptive_media else (shell, canvas)
        for widget in compact_widgets:
            if widget.has_class("library-notes-compact") != legacy_compact:
                widget.set_class(legacy_compact, "library-notes-compact")
        adaptive_compact = self._library_notes_compact and adaptive_reader
        if adaptive_media:
            # Media's Task 1 projection is the single class writer and the
            # presentation-epoch/floor producer for its adaptive shell.
            self._project_library_media_stage_classes(shell)
        elif shell.has_class("library-adaptive-compact") != adaptive_compact:
            shell.set_class(adaptive_compact, "library-adaptive-compact")
        if self._apply_library_emergency_geometry(
            shell=shell,
            rail=rail,
            canvas=canvas,
            rail_handle=rail_handle,
        ):
            return
        try:
            notes_canvas = canvas.query_one("#library-notes-canvas", LibraryNotesCanvas)
        except (NoMatches, QueryError):
            pass
        else:
            if notes_canvas.compact != self._library_notes_compact:
                notes_canvas.apply_compact_presentation(self._library_notes_compact)
        try:
            notes_work = self.query_one("#library-note-work-pane", LibraryNoteWorkPane)
        except (NoMatches, QueryError):
            pass
        else:
            if notes_work.compact != self._library_notes_compact:
                notes_work.apply_compact_presentation(self._library_notes_compact)
        try:
            media_canvas = canvas.query_one("#library-media-canvas", LibraryMediaCanvas)
        except (NoMatches, QueryError):
            pass
        else:
            if (
                not self.query(".library-media-route")
                and media_canvas.compact != self._library_notes_compact
            ):
                media_canvas.apply_compact_presentation(self._library_notes_compact)
        if adaptive_reader:
            # The adaptive shell owns pane visibility. The legacy compact
            # stage toggles below predate the permanent reader work panes and
            # would hide retained siblings or move focus to an unrelated
            # legacy handle.
            self._sync_library_ordinary_rail_width_contract()
            return
        compact_single_stage = (
            self._library_notes_compact and self._library_notes_compact_stage_applies()
        )
        wide_focused_task = (
            not self._library_notes_compact
            and self._library_notes_focused_task_active()
        )
        single_stage = compact_single_stage or wide_focused_task
        manually_collapsed = self._library_rail_collapsed and not single_stage
        rail_display = (
            False
            if wide_focused_task
            else (not compact_single_stage or self._library_notes_stage == "rail")
            and not manually_collapsed
        )
        canvas_display = (
            True
            if wide_focused_task
            else (not compact_single_stage or self._library_notes_stage == "notes")
        )
        handle_display = manually_collapsed
        if rail_handle is not None and rail_handle.display != handle_display:
            rail_handle.display = handle_display
        if rail.display != rail_display:
            rail.display = rail_display
        if canvas.display != canvas_display:
            canvas.display = canvas_display
        try:
            collapse = rail.query_one("#library-rail-collapse", Button)
        except (NoMatches, QueryError):
            pass
        else:
            collapse.display = not single_stage
        for selector in (
            "#library-notes-source-database",
            "#library-notes-source-separator",
            "#library-notes-source-files",
        ):
            try:
                source_control = self.query_one(selector, Widget)
            except (NoMatches, QueryError):
                continue
            source_control.display = not wide_focused_task
        try:
            task_return = self.query_one("#library-notes-task-return", Button)
        except (NoMatches, QueryError):
            pass
        else:
            task_return.display = wide_focused_task
        try:
            note_back = self.query_one("#library-note-back", Button)
        except (NoMatches, QueryError):
            pass
        else:
            note_back.display = not wide_focused_task
        self._sync_library_ordinary_rail_width_contract()
    def _library_notes_work_session_reader_width(self) -> int | None:
        """Return the settled reader width for the active Notes authority."""
        try:
            if self._library_notes_source == LIBRARY_NOTES_SOURCE_FILES:
                workspace = self._library_file_notes_workspace
                if workspace is None or not workspace.is_mounted:
                    return None
                shell = workspace.query_one(
                    "#library-file-notes-reader-shell",
                    LibraryAdaptiveReaderShell,
                )
            else:
                shell = self.query_one(
                    ".library-notes-route",
                    LibraryAdaptiveReaderShell,
                )
        except (NoMatches, QueryError):
            return None
        return shell.region.width if shell.region.width > 0 else None
    def _dispatch_library_notes_work_session(
        self,
        event: NotesWorkSessionEvent,
        *,
        reader_width: int | None = None,
        sync_layout: bool = True,
    ) -> bool:
        """Apply one named transient Notes lifecycle event."""
        if event in {
            NotesWorkSessionEvent.DATABASE_IDENTITY_CLEARED,
            NotesWorkSessionEvent.FOLDER_IDENTITY_CLEARED,
            NotesWorkSessionEvent.AUTHORITY_CHANGED,
            NotesWorkSessionEvent.FOLDER_ROOT_CHANGED,
            NotesWorkSessionEvent.LEFT_NOTES,
        }:
            self._library_notes_work_session_activation_pending = False
        phase = reduce_notes_work_session(
            self._library_notes_work_session_phase,
            event,
            reader_width=(
                self._library_notes_work_session_reader_width()
                if reader_width is None
                and event is NotesWorkSessionEvent.EDITABLE_ITEM_OPENED
                else reader_width
            ),
        )
        if phase is self._library_notes_work_session_phase:
            return False
        self._library_notes_work_session_phase = phase
        if sync_layout:
            if self._library_notes_source == LIBRARY_NOTES_SOURCE_FILES:
                self._sync_library_file_notes_reader_layout_from_shell()
            else:
                self._sync_library_notes_reader_layout_from_shell()
        return True
    def _library_notes_work_first_preferences(
        self,
        preferences: AdaptiveReaderLayoutPreferences,
    ) -> AdaptiveReaderLayoutPreferences:
        """Derive the Library-only work-first override."""
        if self._import_review_owns_the_pane():
            # task-32250 AC#6: approving 59 database writes is the task in
            # hand. The review used to get about 120 of 235 columns -- and
            # spend the loss on the row's own outcome clause -- while the
            # Notes list it is not about kept its share.
            #
            # Checked BEFORE the broader rule below because it is the
            # stronger answer for a narrower state: mid-review Import once
            # takes the Library rail's columns too, not just the list's.
            return dataclasses.replace(
                preferences, library_open=False, items_open=False
            )
        if self._library_notes_view in LIBRARY_NOTES_FULL_CANVAS_VIEWS:
            # task-32259 AC#2: Import once and Add from files are whole
            # tasks, not a second reading pane -- the same reasoning as
            # task-32250 above, applied to every phase of both of them
            # rather than to the two phases that write. The list closes to
            # its grip while the task is in hand and comes straight back
            # with it; the persisted preference is untouched, exactly like
            # the work-session override below.
            return dataclasses.replace(preferences, items_open=False)
        if self._library_notes_work_session_phase is NotesWorkSessionPhase.ACTIVE:
            return dataclasses.replace(preferences, library_open=False)
        return preferences

    def _import_review_owns_the_pane(self) -> bool:
        """Return whether Import once is mid-decision in the work pane."""
        if self._library_notes_view != "import":
            return False
        snapshot = getattr(self, "_library_note_import_snapshot", None)
        return getattr(snapshot, "phase", "") in {"review", "importing", "interrupted"}
    def _set_library_notes_source(
        self,
        source: Literal["database", "files"],
    ) -> bool:
        """Set one admitted Notes authority and reset only on a real change."""
        if source == self._library_notes_source:
            return False
        self._library_notes_source = source
        self._library_notes_focus_intent_generation += 1
        self._dispatch_library_notes_work_session(
            NotesWorkSessionEvent.AUTHORITY_CHANGED,
            sync_layout=False,
        )
        return True
    def _dispatch_database_note_identity_cleared(self) -> bool:
        """Reset only when a Database selected/loaded identity is cleared."""
        if not self._selected_note_id and self._library_note_session.snapshot is None:
            return False
        return self._dispatch_library_notes_work_session(
            NotesWorkSessionEvent.DATABASE_IDENTITY_CLEARED
        )
    def _activate_database_note_work_session(self, note_id: str) -> None:
        """Activate after the admitted editor has settled its real shell width."""
        if (
            not self._library_notes_work_session_activation_pending
            or self._library_notes_source != LIBRARY_NOTES_SOURCE_DATABASE
            or self._library_notes_view != "editor"
            or self._selected_note_id != note_id
            or self._library_note_session.snapshot is None
        ):
            return
        reader_width = self._library_notes_work_session_reader_width()
        if reader_width is None:
            return
        self._library_notes_work_session_activation_pending = False
        self._dispatch_library_notes_work_session(
            NotesWorkSessionEvent.EDITABLE_ITEM_OPENED,
            reader_width=reader_width,
        )
    def _library_file_notes_layout_previous(
        self,
        previous: AdaptiveReaderEffectiveLayout | None,
        *,
        unlinked: bool,
    ) -> AdaptiveReaderEffectiveLayout | None:
        """The layout to use as hysteresis for this resolve, or None.

        TASK-34000.30 (N-37): an unlinked layout budgets no file list, so as
        the previous layout it would keep the list shut near a breakpoint on
        the first linked resolve. That resolve is a fresh visit instead.
        """
        crossed_to_linked = self._file_notes_layout_was_unlinked and not unlinked
        self._file_notes_layout_was_unlinked = unlinked
        return None if crossed_to_linked else previous
    def _sync_library_file_notes_reader_layout_from_shell(
        self,
        priority: Literal["library", "items"] | None = None,
        *,
        manual_reopen: PaneName | None = None,
        automatic_priority: bool = True,
    ) -> None:
        """Resolve the settled Folder Files shell and patch it in place."""
        workspace = self._library_file_notes_workspace
        if workspace is None or not workspace.is_mounted:
            return
        try:
            shell = workspace.query_one(
                "#library-file-notes-reader-shell", LibraryAdaptiveReaderShell
            )
        except (NoMatches, QueryError):
            return
        width = shell.region.width
        if width <= 0:
            return
        # TASK-41601: the workspace learns its width from its own Resize,
        # which can arrive after this first sync. Its stale narrow flag opened
        # the Files pane at 80 columns for a frame, and focus landed in it.
        workspace._apply_responsive_layout(workspace.size.width)
        previous = self._library_file_notes_reader_layout
        if (
            previous.reader_width == 0
            and previous.library_width == 0
            and previous.items_width == 0
        ):
            previous = None
        unlinked = workspace.root is None
        crossed_to_linked = self._file_notes_layout_was_unlinked and not unlinked
        if unlinked:
            self._file_notes_unlinked_focus_generation = (
                self._library_notes_focus_intent_generation
            )
        previous = self._library_file_notes_layout_previous(
            previous, unlinked=unlinked
        )
        if priority is None and automatic_priority and not unlinked:
            if workspace.narrow and workspace._narrow_view == "navigator":
                priority = "items"
            elif previous is not None and previous.priority_pane == "items":
                previous = dataclasses.replace(previous, priority_pane=None)
        preferences = self._library_notes_work_first_preferences(
            self._library_file_notes_reader_preferences
        )
        if unlinked:
            # TASK-34000.30 (N-37): no file list or editor before a folder is
            # linked, so the rail is budgeted against the empty state alone
            # (open at 120x36). Not persisted.
            preferences = dataclasses.replace(preferences, items_open=False)
        elif workspace.narrow and workspace._narrow_view == "editor":
            preferences = dataclasses.replace(preferences, items_open=False)
        layout = resolve_adaptive_reader_layout(
            width,
            preferences,
            LIBRARY_FILE_NOTES_READER_PROFILE,
            previous=previous,
            priority=priority,
        )
        workspace.sync_reader_layout(layout, manual_reopen=manual_reopen)
        self._library_file_notes_reader_layout = layout
        if crossed_to_linked:
            self.call_after_refresh(
                self._reland_library_file_notes_arrival_focus,
                self._file_notes_unlinked_focus_generation,
            )
    def _reland_library_file_notes_arrival_focus(self, generation: int) -> None:
        """Land Folder files' arrival target once a link has opened its panes.

        TASK-34000.30 final review I-1: a folder adopted from config (or
        picked) after the arrival's focus restore links under the empty state
        that restore focused. Hiding it reset focus to nothing; or the
        restore, run while the file list was still shut, settled for
        Change…. The first linked resolve lands the arrival target again --
        the Files search box when its pane is open, else Change… -- but only
        when focus is on nothing, on a hidden control, or still on the
        Change… the arrival chose with no user focus move since.

        Args:
            generation: The focus-intent generation at the last unlinked
                resolve.
        """
        if self._library_notes_source != LIBRARY_NOTES_SOURCE_FILES:
            return
        workspace = self._library_file_notes_workspace
        if workspace is None or workspace.root is None or not workspace.is_mounted:
            return
        focused = self.focused
        if focused is not None and all(
            node.display for node in focused.ancestors_with_self
            if isinstance(node, Widget)
        ):
            untouched = generation == self._library_notes_focus_intent_generation
            if not (untouched and focused.id == "file-notes-choose-root"):
                return
        self._library_notes_authority_focus["files"] = None
        self._restore_library_notes_authority_focus("files")
    def _mirror_library_notes_reader_preference(
        self,
        key: Literal["library_open", "items_open"],
        value: bool,
    ) -> None:
        """Mirror one optimistic Notes pane choice into app config."""
        app_config = getattr(self.app_instance, "app_config", None)
        if not isinstance(app_config, dict):
            return
        library_config = app_config.setdefault("library", {})
        if not isinstance(library_config, dict):
            library_config = {}
            app_config["library"] = library_config
        section_name = "reader" if key == "library_open" else "notes_reader"
        section = library_config.setdefault(section_name, {})
        if not isinstance(section, dict):
            section = {}
            library_config[section_name] = section
        section[key] = value
    def _mirror_library_file_notes_reader_preference(
        self,
        key: Literal["library_open", "items_open"],
        value: bool,
    ) -> None:
        """Mirror one optimistic Folder Files pane choice into app config."""
        app_config = getattr(self.app_instance, "app_config", None)
        if not isinstance(app_config, dict):
            return
        library_config = app_config.setdefault("library", {})
        if not isinstance(library_config, dict):
            library_config = {}
            app_config["library"] = library_config
        section_name = "reader" if key == "library_open" else "notes_reader"
        config_key = "library_open" if key == "library_open" else "files_tree_open"
        section = library_config.setdefault(section_name, {})
        if not isinstance(section, dict):
            section = {}
            library_config[section_name] = section
        section[config_key] = value
    def _queue_library_notes_settled_focus_restore(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Repeat restoration after resize layout settles, then sample it."""
        self.call_later(
            self._defer_library_notes_settled_focus_restore,
            expected,
            guard,
        )
    def _defer_library_notes_settled_focus_restore(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Cross the extra turn Textual may need to finish scrollbar layout."""
        self.call_later(
            self._restore_library_notes_settled_focus,
            expected,
            guard,
        )
    def _restore_library_notes_settled_focus(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Apply the tuple after geometry clamps and queue its actual position."""
        if not self._library_notes_restore_guard_is_current(guard):
            return
        self._restore_library_notes_focus_identity(expected, guard)
        self.call_later(
            self._restore_library_notes_final_scroll,
            expected,
            guard,
        )
    def _restore_library_notes_final_scroll(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Reapply the exact offset after deferred focus visibility has settled."""
        if not self._library_notes_restore_guard_is_current(guard):
            return
        self._library_notes_restoring_focus = True
        try:
            self._restore_library_notes_scroll_offset(expected, guard)
        finally:
            self._library_notes_restoring_focus = False
        self.call_later(
            self._settle_library_notes_final_scroll,
            expected,
            guard,
        )
    def _settle_library_notes_final_scroll(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Win the last focus-visibility clamp before recording the tuple."""
        if not self._library_notes_restore_guard_is_current(guard):
            return
        self._library_notes_restoring_focus = True
        try:
            self._restore_library_notes_scroll_offset(expected, guard)
        finally:
            self._library_notes_restoring_focus = False
        # A Markdown preview recalculates its virtual height on the refresh
        # after compact CSS is applied. The earlier immediate restores can
        # therefore see max_scroll_y == 0 and clamp a retained offset away.
        # Cross that refresh once, then restore and sample the laid-out owner.
        self.call_after_refresh(
            self._restore_library_notes_scroll_after_layout,
            expected,
            guard,
        )
    def _restore_library_notes_scroll_after_layout(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Restore and record a portable offset after descendant layout settles."""
        if not self._library_notes_restore_guard_is_current(guard):
            return
        self._library_notes_restoring_focus = True
        try:
            clamped = self._restore_library_notes_scroll_offset(expected, guard)
        finally:
            self._library_notes_restoring_focus = False
        if clamped is not None:
            # TASK-40299: on a busy loop the owner can still be unlaid out here
            # (0 wide, no range) and the offset clamps to 0; rerun on its layout.
            clamped._library_notes_layout_retry = (expected, guard)
            if not getattr(clamped, "_library_notes_layout_observed", False):
                clamped._library_notes_layout_observed = True
                self.watch(
                    clamped,
                    "virtual_size",
                    partial(self._retry_library_notes_scroll_on_layout, clamped),
                    init=False,
                )
        self._record_library_notes_presented_focus(expected, guard)
    def _retry_library_notes_scroll_on_layout(self, owner: Widget) -> None:
        """Rerun a clamped after-layout restore once its owner lays out."""
        retry, owner._library_notes_layout_retry = owner._library_notes_layout_retry, None
        if retry is not None:
            self._restore_library_notes_scroll_after_layout(*retry)
    def _record_library_notes_presented_focus(
        self,
        expected: LibraryNotesFocusIdentity,
        guard: _LibraryNotesRestoreGuard | None = None,
    ) -> None:
        """Remember the actual clamped position for user-change detection."""
        if not self._library_notes_restore_guard_is_current(guard):
            return
        self._install_library_notes_scroll_observers()
        current = self._capture_library_notes_focus_identity()
        if (
            current.region == expected.region
            and current.note_id == expected.note_id
            and current.semantic_role == expected.semantic_role
        ):
            self._library_notes_last_presented_focus = current
            self._library_notes_interaction_focus = current
    def _install_library_notes_scroll_observers(self) -> None:
        """Watch only scroll owners the current route can mount (TASK-23025)."""
        regions: tuple[str, ...] = ("rail",)
        if self._library_notes_compact_workflow_active():
            regions = (
                "rail",
                "navigator",
                "editor",
                "preview",
                "context",
                "create",
                "lasting_add",
                "lasting_roots",
            )
        owners: dict[int, Widget] = {}
        for region in regions:
            owner = self._library_notes_scroll_owner(region)
            if owner is not None:
                owners[id(owner)] = owner
        for owner in owners.values():
            if getattr(owner, "_library_notes_scroll_observed", False):
                continue
            owner._library_notes_scroll_observed = True
            self.watch(
                owner,
                "scroll_x",
                partial(self._queue_library_notes_scroll_interaction, owner),
                init=False,
            )
            self.watch(
                owner,
                "scroll_y",
                partial(self._queue_library_notes_scroll_interaction, owner),
                init=False,
            )

    def _queue_library_notes_scroll_interaction(
        self, owner: Widget, old_value: float, new_value: float
    ) -> None:
        """Defer scroll intent so a resize epoch can reject layout clamping."""
        del old_value, new_value
        epoch = self._library_notes_resize_epoch
        programmatic = bool(
            self._library_notes_restoring_focus or self._library_notes_resize_settling
        )
        stage = self._library_notes_focus_stage(self.focused)
        region = "rail" if stage == "rail" else self._library_notes_focus_region()
        active = self._library_notes_workflow_active()
        user_intent = (
            not programmatic
            and (active or stage == "rail")
            and (
                self._library_notes_scroll_owner(region) is owner
                or (
                    active
                    and any(
                        self._library_notes_scroll_owner(pane) is owner
                        for pane in ("rail", "navigator")
                    )
                )
            )
        )
        if user_intent:
            self._library_notes_scroll_intent_generation += 1
        self.call_later(
            self._record_library_notes_scroll_interaction,
            owner,
            epoch,
            user_intent,
        )

    def _record_library_notes_scroll_interaction(
        self, owner: Widget, epoch: int, user_intent: bool
    ) -> None:
        """Cache one settled user scroll without a global Idle hot path."""
        if epoch != self._library_notes_resize_epoch or not self.is_mounted:
            return
        stage = self._library_notes_focus_stage(self.focused)
        if not self._library_notes_workflow_active() and stage != "rail":
            return
        region = "rail" if stage == "rail" else self._library_notes_focus_region()
        if self._library_notes_scroll_owner(region) is not owner:
            return
        identity = self._capture_library_notes_focus_identity(stage_from_focus=True)
        self._library_notes_interaction_focus = identity
        if user_intent:
            self._advance_library_stage_interaction()
            self._library_notes_last_user_scroll_focus = identity
    def _record_library_notes_focus_interaction(
        self, expected: Widget, user_intent: bool
    ) -> None:
        """Capture a settled focus change and attach its current scroll owner."""
        if not self.is_mounted or self.focused is not expected:
            return
        if (
            not self._library_notes_workflow_active()
            and self._library_notes_focus_stage(self.focused) != "rail"
            and not (
                self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
                and self._media_state.view == "list"
            )
        ):
            return
        self._install_library_notes_scroll_observers()
        identity = self._capture_library_notes_focus_identity(stage_from_focus=True)
        self._library_notes_interaction_focus = identity
        if user_intent:
            self._advance_library_stage_interaction()
            self._library_notes_last_user_focus = identity
    def _remember_library_notes_responsive_focus(
        self, identity: LibraryNotesFocusIdentity
    ) -> LibraryNotesFocusIdentity:
        """Keep offsets that an expanded viewport temporarily clamps away."""
        previous = self._library_notes_responsive_focus_memory
        same_target = bool(
            previous is not None
            and previous.region == identity.region
            and previous.note_id == identity.note_id
            and previous.semantic_role == identity.semantic_role
        )
        if (
            same_target
            and previous is not None
            and previous.scroll_offset is not None
            and identity.scroll_offset is not None
        ):
            user_scroll = self._library_notes_last_user_scroll_focus
            user_changed_since_transition = bool(
                self._library_notes_scroll_intent_generation
                != self._library_notes_transition_scroll_generation
                and user_scroll is not None
                and user_scroll.region == identity.region
                and user_scroll.note_id == identity.note_id
                and user_scroll.semantic_role == identity.semantic_role
            )
            current_x, current_y = identity.scroll_offset
            previous_x, previous_y = previous.scroll_offset
            if not user_changed_since_transition:
                current_x, current_y = previous_x, previous_y
            identity = dataclasses.replace(
                identity, scroll_offset=(current_x, current_y)
            )
        self._library_notes_responsive_focus_memory = identity
        return identity
    def _update_library_notes_responsive_state(self) -> None:
        """Measure the invariant shell allocation and transition only on crossing."""
        if not self.is_mounted:
            return
        try:
            width = self.query_one("#library-shell-grid").region.width
        except (NoMatches, QueryError):
            return
        if width <= 0:
            return
        self._sync_library_ingest_rail_for_width(width)
        self._sync_library_ordinary_rail_width_contract()
        self._apply_library_notes_stage_visibility_for_resize()
        compact = width < LIBRARY_NOTES_COMPACT_BREAKPOINT
        if compact == self._library_notes_compact:
            self._library_notes_pre_resize_focus = None
            return
        identity = self._library_notes_pre_resize_focus or (
            self._capture_library_notes_focus_identity(stage_from_focus=True)
        )
        self._library_notes_pre_resize_focus = None
        identity = self._remember_library_notes_responsive_focus(identity)
        self._transition_library_notes_presentation(compact, identity)
    def _mark_library_notes_user_interaction(self) -> None:
        """Real input ends resize suppression and a leaked restore guard (TASK-32171)."""
        self._library_notes_resize_settling = self._library_notes_restoring_focus = False
    def _apply_library_notes_footer_context(self) -> None:
        """Persist region help and hide only compact Notes ancillary indicators."""
        shortcuts = self._library_notes_footer_shortcuts()
        registration = ("library", tuple(shortcuts))
        if self._footer_shortcut_registration != registration:
            self.register_footer_shortcuts(source="library", shortcuts=shortcuts)
        hide_ancillary = bool(
            self._library_notes_compact
            and self._library_notes_stage == "notes"
            and self._library_notes_workflow_active()
        )
        # TASK-23025: this method runs on EVERY screen refresh (see the
        # ``refresh`` override), several times per resize frame and focus
        # change -- resolve the stable footer chrome through the ref cache
        # and skip the no-op display writes.
        for selector in (
            "#footer-word-count",
            "#footer-token-count",
            "#internal-db-size-indicator",
        ):
            indicator = self._library_layout_ref(selector)
            if indicator is not None and indicator.display == hide_ancillary:
                indicator.display = not hide_ancillary
    def _rehydrate_library_notes_after_recompose(
        self, restore: _LibraryNotesRecomposeCapture
    ) -> None:
        """Reapply the live coordinator snapshot and portable presentation tuple."""
        if (
            not self.is_mounted
            or restore.recompose_generation != self._library_notes_recompose_generation
        ):
            return
        snapshot = self._library_note_session.snapshot
        session_matches = restore.session_generation is None or bool(
            snapshot is not None
            and snapshot.note_id == restore.focus.note_id
            and snapshot.session_generation == restore.session_generation
        )
        revision_matches = restore.draft_revision is None or bool(
            snapshot is not None and snapshot.draft_revision == restore.draft_revision
        )
        presentation_matches = session_matches and revision_matches
        pending_focus = (
            self._library_notes_pending_focus_identity
            if self._library_notes_pending_focus_generation
            == self._library_notes_navigation_generation
            else None
        )
        focus_identity = pending_focus or restore.focus
        may_restore_focus = pending_focus is not None or presentation_matches
        explicit_stage_intent = self._library_notes_explicit_stage_intent
        if (
            self._library_notes_compact
            and may_restore_focus
            and not explicit_stage_intent
        ):
            self._library_notes_stage = focus_identity.stage
        self._apply_library_notes_stage_visibility()
        if snapshot is not None and session_matches:
            if snapshot.in_conflict:
                self._library_note_preview = False
                self._library_note_context = False
            elif presentation_matches:
                self._library_note_preview = restore.preview
                self._library_note_context = restore.context
            if presentation_matches:
                self._library_note_confirming_delete = restore.confirming_delete
            self._apply_library_note_presentation_state()
            self.call_after_refresh(
                self._arm_library_note_editor, restore.recompose_generation
            )
        self._apply_library_notes_footer_context()
        if may_restore_focus:
            guard = _LibraryNotesRestoreGuard(
                recompose_generation=restore.recompose_generation,
                scroll_generation=restore.scroll_generation,
                focus_generation=restore.focus_generation,
            )
            self._restore_library_notes_focus_identity(focus_identity, guard)
            self.call_after_refresh(
                self._queue_library_notes_settled_focus_restore,
                focus_identity,
                guard,
            )
        if explicit_stage_intent:
            self._library_notes_explicit_stage_intent = False
    async def action_library_notes_new(self) -> None:
        """Create a blank note and open it, once the active draft flushes.

        task-32356 (critique #10, A cap 10): both keys bound to this action
        (`n` and `ctrl+n`, task-32138) used to land on the Create canvas --
        a nine-option chooser whose answer is Blank note nearly every time.
        They now create that note directly and land in its editor.

        The Create ROUTE is still selected first, exactly as before, and
        only the press it was waiting for is supplied here. That route owns
        guards this action must not re-implement: the File Notes flush and
        transition admission, the database-source normalization Create
        needs, and the Notes session's own exit flush -- each of which can
        REFUSE. A refusal leaves the selected row where it was, which is
        the condition checked below: a failed flush must keep the reader in
        the editor with their unsaved text, never silently swap it for a
        new empty note (``test_library_note_shortcut_navigation_cannot_
        bypass_failed_flush``).

        The Create canvas keeps the templates and stays one press away on
        the rail's ``Create > New note`` row, the Notes list's ``New``
        button and the landing hub's ``New note`` action.
        """
        await self._select_library_rail_row(LIBRARY_ROW_CREATE_NOTE)
        if self._library_selected_row_id != LIBRARY_ROW_CREATE_NOTE:
            return
        self._start_library_blank_note()
    def action_library_notes_focus_filter(self) -> None:
        """Focus Navigator Filter without claiming literal input keystrokes."""
        self._focus_library_notes_filter_input()
        try:
            self.query_one("#library-notes-filter", Input).scroll_visible(
                animate=False, force=True, immediate=True
            )
        except (NoMatches, QueryError):
            return
    def _show_library_note_shortcut_refusal(self, message: str) -> None:
        """Keep a blocked local action visible in status and notification."""
        self._library_note_shortcut_status = message
        self._apply_library_note_presentation_state()
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")
    async def action_library_notes_escape(self) -> None:
        """Follow the visible Notes Back hierarchy without bypassing vetoes."""
        snapshot = self._library_note_session.snapshot
        if self._library_note_confirming_delete:
            if self._library_note_session.destructive_running:
                self._show_library_note_shortcut_refusal(
                    "Delete is running — wait for it to finish."
                )
                return
            admission = self._library_note_session.destructive_admission
            if (
                admission is not None
                and not self._library_note_session.cancel_destructive(admission)
            ):
                self._show_library_note_shortcut_refusal(
                    "Delete is running — wait for it to finish."
                )
                return
            self._restore_library_note_delete_origin()
            return
        if snapshot is not None and (
            snapshot.in_conflict
            or self._library_note_session.conflict_resolution_running
        ):
            self._show_library_note_shortcut_refusal(
                "Conflict locked — choose Overwrite or Reload before leaving."
            )
            self._focus_library_note_conflict_callout()
            return
        if self._library_note_context:
            self._library_note_context = False
            self._apply_library_note_presentation_state()
            self._focus_library_note_control("#library-note-context")
            return
        if self._library_notes_select_mode and self._notes_state.select_actions_visible:
            # TASK-34000.29 (N-14): an open Actions… chooser closes first and
            # hands focus back to its opener; select mode stays.
            self._notes_state.select_actions_visible = False
            _sync_library_canvas(
                self,
                "notes",
                then=lambda: self._focus_library_note_control(
                    "#library-notes-select-actions"
                ),
            )
            return
        if self._library_notes_select_mode:
            self._library_notes_select_mode = False
            self._library_notes_row_selection.clear()
            self._notes_state.select_actions_visible = False
            _sync_library_canvas(
                self,
                "notes",
                then=lambda: self._focus_library_note_control(
                    "#library-notes-select-toggle"
                ),
            )
            return
        if self._library_notes_view == "trash":
            # task-32144: the Trash view's own Escape, sharing the one exit
            # its Back button uses. Placed before the editor branch because
            # the branches below read the selected rail row and this one has
            # no business depending on it.
            self._leave_library_notes_trash()
            return
        if self._library_notes_view == "editor":
            # P0 (found independently by task-3315 and at dev 4d0232358):
            # this called `_back_from_library_note_editor()`, a method that
            # never existed in ANY commit (introduced dangling on the
            # notes-adaptive branch at e453e9099, "feat(notes): preserve
            # focus across compact stages") -- a real Escape keypress from
            # the note editor raised an uncaught AttributeError that
            # terminated the whole app. Route through the one shared Back
            # seam the "‹ Back to list" button and
            # `action_library_note_editor_back` already use (dirty-flush +
            # veto + session-blank GC + list restore) instead of inventing
            # a second exit path.
            #
            # task-32133 AC#1: a veto (invalid title, a failed/conflicted
            # flush, ...) used to return here silently -- live, with a
            # whitespace-padded title, Escape did nothing and said nothing,
            # and "Discard new note" had already disappeared, leaving no
            # visible way out at all. Fix round 1 Important 1: the notify
            # now lives IN ``_exit_library_note_editor_guarded`` itself (the
            # shared seam three other callers also use), not duplicated
            # here -- this call gets it for free.
            await self._exit_library_note_editor_guarded()
            return
        if self._library_selected_row_id == LIBRARY_ROW_CREATE_NOTE:
            if self._library_note_create_running:
                notify = getattr(self.app_instance, "notify", None)
                if callable(notify):
                    notify(
                        "Create is running — wait for it to finish.", severity="warning"
                    )
                return
            self._library_note_create_status = ""
            await self._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
            return
        if self._library_notes_view in {"lasting_add", "lasting_roots"}:
            # TASK-34000.40 fix round 1 (review R0 I-1): Escape goes where the
            # visible back control goes -- "‹ Sync folders" for a review opened
            # from Manage sync folders. A running step keeps the key inert, as
            # ``_exit_library_notes_lasting_sync`` does.
            if (
                LibraryNotesController._library_notes_lasting_back_returns_to_roots(self)
                and self._library_notes_sync_controller.snapshot.phase
                not in {"checking", "activating"}
            ):
                LibraryNotesController._return_to_library_notes_sync_roots(self)
                return
            await self._exit_library_notes_lasting_sync()
            return
        if self._library_notes_view == "import":
            # TASK-34000.40 N-34 (AC#5): Escape is "‹ Notes" -- a navigation
            # key may not stop a half-imported folder. A running import keeps
            # running; the toolbar's "View import" re-enters it, progress and
            # "Cancel import" included. Ruling T10-c: a running CHECK still
            # cancels, because one that finished while the user was away would
            # be lost (Add from files ▸ Import once starts a new selection) and
            # a check writes nothing.
            phase = self._library_note_import_controller.snapshot.phase
            if phase is NoteImportPhase.CHECKING:
                self._library_note_import_controller.cancel()
                return
            self._library_notes_view = "list"
            _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
            return
        if self._library_notes_sort_choices_visible:
            self._library_notes_sort_choices_visible = False
            _sync_library_canvas(
                self,
                "notes",
                then=lambda: self._focus_library_note_control("#library-notes-sort"),
            )
            return
        self._advance_library_stage_interaction()
        self._library_notes_stage = "rail"
        self._library_notes_explicit_stage_intent = False
        self._supersede_library_notes_navigation()
        if self.query(".library-notes-route"):
            # The adaptive shell keeps all three owners mounted, so Escape
            # from Navigator moves toward Library by granting that pane one
            # effective-layout priority. This is deliberately not persisted:
            # the user's requested pane preferences remain authoritative and
            # return on the next unconstrained layout. Resolve visibility
            # before restoring focus so a narrow shell never strands focus in
            # the auto-collapsed Library pane.
            self._sync_library_notes_reader_layout_from_shell(priority="library")
        self._apply_library_notes_stage_visibility()
        self._apply_library_notes_footer_context()
        # task-32233: from the plain Notes list, converge on the ONE focus-rail
        # hop `/`, F6 and every sibling list canvas's Escape already use
        # (`_library_list_focus_rail_target`), because that is what the
        # footer's "esc focus rail" chip promises.
        #
        # This binding is declared FIRST among the screen's many Escape entries
        # and its gate is True across the whole Notes workflow, so on the list
        # it is the only path the key ever takes -- `library_list_focus_rail`,
        # declared last, was never reached. Restoring the rail ROW instead left
        # the caret where it was (the filter box, once this restore resolved
        # the navigator region) and the next printable key was typed into it:
        # live at dev 1077ac2dad, `/ read esc n` put "n" back in the filter.
        if self._screen._library_list_canvas_showing_list():
            rail_target = self._screen._library_list_focus_rail_target().lstrip("#")
            if rail_target and (getattr(self.focused, "id", "") or "") == rail_target:
                # ...except when the caret is ALREADY standing on the hop's
                # destination: the hop would be inert and the next printable
                # key typed into the rail box -- task-32051's exact finding,
                # which `library_blur_text_field` exists to close on every
                # other canvas and which never fires here for the reason
                # above. Reach that same shared action directly. This is the
                # one rule the screen's own gate states; it is not restated
                # anywhere else.
                self._screen.action_library_blur_text_field()
                return
            # Delivered as the canvas sync's explicit `then` (the shape the
            # branches above use), NOT `call_after_refresh`: a canvas recompose
            # already in flight restores the identity it captured before the
            # key -- the list row -- and a bare deferred hop lands BEFORE that
            # restore and is silently undone. `_restore_then_explicit` runs the
            # notes restore first and the explicit follow-up last, so the hop
            # is what the user is left with.
            _sync_library_canvas(
                self, "notes", then=self._screen.action_library_list_focus_rail
            )
            return
        identity = LibraryNotesFocusIdentity(
            stage="rail",
            region="navigator",
            note_id=None,
            semantic_role=f"library-row:{self._library_selected_row_id}",
        )
        self.call_after_refresh(self._restore_library_notes_focus_identity, identity)
    def _library_note_editor_active(self) -> bool:
        """True while the in-canvas DATABASE note editor is the live view (task-2856).

        Scoped to Database Notes so this never
        overlaps ``_file_notes_active()`` -- Files mode has its own
        dedicated Escape gate and never sets ``_library_notes_view``.
        """
        return (
            self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            and getattr(
                self,
                "_library_notes_source",
                LIBRARY_NOTES_SOURCE_DATABASE,
            )
            == LIBRARY_NOTES_SOURCE_DATABASE
            and getattr(self, "_library_notes_view", "list") == "editor"
        )
    @staticmethod
    def _note_word_count(content: str) -> int:
        """Count words in a Library note body for the meta line's status text.

        Counts whitespace-delimited runs via a regex scan instead of
        ``len(content.split())``, which would materialize a full list of
        every word just to throw it away -- wasteful for the very large
        note bodies this editor allows (see ``LIBRARY_NOTE_CONTENT_MAX_CHARS``).

        Args:
            content: The note body text to count words in.

        Returns:
            The number of whitespace-delimited words.
        """
        return sum(1 for _ in re.finditer(r"\S+", content))
    def _library_notes_user_id(self) -> str:
        """Return the notes-service user id, falling back to the shared default."""
        return getattr(self.app_instance, "notes_user_id", None) or "default_user"
    async def _notes_true_count_or_none(
        self, count_notes: Any, **kwargs: Any
    ) -> int | None:
        """Fetch the authoritative local notes total, degrading quietly on failure.

        Runs inside the same ``asyncio.gather`` as the paginated ``list_notes``
        fetch (see ``_list_local_source_snapshot``). ``list_notes`` on the
        real local backend returns a plain list with no total, so the rail
        badge would otherwise always show the "showing up to N" sample-cap
        suffix. When the seam is missing entirely, the caller never invokes
        this method (guarded by ``callable(count_notes)``); when it *is*
        present but raises here, the failure is swallowed and ``None`` is
        returned so the caller falls back to the paginated response's own
        record count instead of surfacing an error or failing the whole
        snapshot fetch.

        Args:
            count_notes: The bound ``count_notes`` callable to invoke.
            **kwargs: Forwarded to ``count_notes`` (``scope``, ``user_id``).

        Returns:
            The exact notes count, or ``None`` if the call failed or
            returned something other than an ``int``.
        """
        try:
            result = await self._run_library_service_call(
                count_notes, isolate_in_worker=True, **kwargs
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Failed to fetch exact local notes count; using sample count."
            )
            return None
        return result if isinstance(result, int) else None
    def _selected_library_notes_tree_row(self):
        """Return the selected visible placement, if it still survives."""
        projection = self._build_library_notes_tree_projection()
        if projection is None:
            return None
        return projection.row(self._library_notes_tree_selected_placement_id)
    async def _page_library_notes_folder_targets(
        self,
        query: str,
        offset: int,
        *,
        exclude_subtree_of: str | None = None,
    ) -> NoteFolderChildPage:
        """One folder-picker page over EVERY active folder (TASK-34000.28, N-23).

        Replaces ``_library_notes_folder_target_options``, which offered only
        the folders this visit's tree had loaded -- so a nested folder under a
        collapsed parent could not be chosen. The picker
        (``LibraryNoteFolderTargetDialog``) calls this as its loader.

        Args:
            query: The picker's filter text, matched anywhere in a path.
            offset: Zero-based offset into the path order.
            exclude_subtree_of: The folder being moved, offered neither itself
                nor beneath itself; ``None`` for a note placement.

        Returns:
            The scope service's exact page of matching folders.
        """
        from ...Widgets.Library.library_note_folder_dialog import (
            FOLDER_TARGET_PAGE_SIZE,
        )

        return await self.app_instance.notes_scope_service.page_note_folders(
            scope="local_note",
            query=query,
            limit=FOLDER_TARGET_PAGE_SIZE,
            offset=offset,
            exclude_subtree_of=exclude_subtree_of,
            user_id=self._library_notes_user_id(),
        )
    def _remove_library_note_source_record(self, note_id: str) -> None:
        """Patch one successful delete into the cached Notes rows and count."""
        target_id = str(note_id)
        records = self._local_source_records.get("notes", ())
        self._local_source_records["notes"] = tuple(
            record for record in records if self._source_record_id(record) != target_id
        )
        self._local_source_counts["notes"] = max(
            self._local_source_counts.get("notes", 0) - 1,
            0,
        )
    def _append_library_note_source_record(self, record: Mapping[str, Any]) -> bool:
        """Append one newly active note and increment the exact rail count."""
        note_id = self._source_record_id(record)
        if not note_id:
            return False
        records = self._local_source_records.get("notes", ())
        if any(self._source_record_id(item) == note_id for item in records):
            return False
        self._local_source_records["notes"] = records + (dict(record),)
        self._local_source_counts["notes"] = (
            self._local_source_counts.get("notes", 0) + 1
        )
        return True
    def _library_notes_canvas_kwargs(self) -> dict[str, Any]:
        """Return every compose input for the mounted Database Notes canvas."""
        server_source = uses_server_notes_source(self)
        tree_projection = None if server_source else self._build_library_notes_tree_projection()
        # task-32172 narrowed task-32128's "the tree arriving closes the
        # chooser" pass: the tree composes Sort itself now, so only the one
        # case the canvas still refuses to paint -- a filter window, whose
        # order belongs to the search seam -- has to close the MODE too.
        # Same predicate as the canvas, so the two cannot drift.
        if self._library_notes_sort_choices_visible and notes_sort_is_blocked(
            tree_projection=tree_projection,
            filter_value=self._library_notes_filter,
        ):
            self._library_notes_sort_choices_visible = False
        values: dict[str, Any] = {
            "list_state": None,
            "sort_mode": self._library_notes_sort,
            "filter_value": self._library_notes_filter,
            "mode": "list",
            "presentation_state": None,
            "import_snapshot": self._library_note_import_snapshot,
            "import_receipt_available": (
                self._library_note_import_controller.snapshot.can_revisit_receipt
            ),
            # Class-forwarded: the kwargs tests run this method on a fake.
            "lasting_sync_snapshot": (
                LibraryNotesController._library_notes_lasting_snapshot_for_canvas(
                    self
                )
            ),
            "tree_projection": tree_projection,
            "tree_selected_placement_id": getattr(
                self, "_library_notes_tree_selected_placement_id", ""
            ),
            "tree_deleted_folder_available": (
                getattr(self, "_library_notes_deleted_folder_receipt", None) is not None
            ),
            # task-32144: the same snapshot feeds the list pane's "Recently
            # deleted (N)" row and the work pane's Trash view.
            "trash": getattr(self, "_library_notes_trash", None),
            "title_placeholder_only": False,
            "compact": self._library_notes_compact,
            # task-32127: the toolbar merges its two action groups only when
            # the pane can hold them; this is the width the reader layout
            # just resolved for the Items pane.
            "pane_width": getattr(
                self._notes_state.reader_layout, "items_width", 0
            ),
            "create_running": self._library_note_create_running,
            "create_status": self._library_note_create_status,
            "load_state": self._library_note_load_state,
            "load_message": self._library_note_load_message,
        }
        if server_source:
            trash = values["trash"]
            if not (trash and trash.enrolled_server):
                values["trash"] = LibraryNotesTrashState(enrolled_server=True, loading=True)
            values["mode"] = "trash" if self._library_notes_view == "trash" else "list"
            return values
        if self._library_selected_row_id == LIBRARY_ROW_CREATE_NOTE:
            values["mode"] = "create"
        elif self._library_notes_view == "import":
            values["mode"] = "import"
        elif self._library_notes_view == "lasting_add":
            values["mode"] = "lasting_add"
        elif self._library_notes_view == "lasting_roots":
            values["mode"] = "lasting_roots"
        elif self._library_notes_view == "trash":
            values["mode"] = "trash"
        elif self._library_notes_view == "editor":
            presentation_state = self._library_note_editor_state()
            if presentation_state is None:
                values["mode"] = "loading"
            else:
                values["mode"] = "editor"
                # task-32548: resolved HERE, where the list's own projection
                # has just been built, rather than inside
                # ``_library_note_presentation_state`` -- that runs on every
                # keystroke in the body, and rebuilding the tree projection
                # per character is work the editor does not need. The suffix
                # only changes when the list does, which is when this runs.
                self._notes_state.open_note_title_suffix = (
                    note_title_tiebreak_suffix(
                        tree_projection, self._selected_note_id
                    )
                )
                values["presentation_state"] = self._library_note_presentation_state()
                values["title_placeholder_only"] = (
                    self._library_note_pending_blank_gc_id is not None
                    and self._library_note_pending_blank_gc_id == self._selected_note_id
                )
        else:
            values["list_state"] = self._build_library_notes_state()
        return values
    def _library_notes_list_canvas_kwargs(self) -> dict[str, Any]:
        """Return list-only inputs for the retained Notes Items pane."""
        values = self._library_notes_canvas_kwargs()
        values.update(
            mode="list",
            list_state=None if uses_server_notes_source(self) else self._build_library_notes_state(),
            presentation_state=None,
            title_placeholder_only=False,
        )
        return values
    def _library_note_work_pane_kwargs(self) -> dict[str, Any]:
        """Return active non-list content for the retained Notes work pane."""
        values = self._library_notes_canvas_kwargs()
        values["list_state"] = None
        return values
    async def _project_library_note_entry_result(
        self,
        *,
        entry_origin: bool,
        then: Callable[[], None] | None = None,
    ) -> LibraryEntryReconcileResult | None:
        """Project one note-load result without a Library-screen fallback."""
        if not self.is_mounted:
            return LibraryEntryReconcileResult.SUPERSEDED if entry_origin else None
        if entry_origin and not self.query("#library-notes-canvas"):
            generation = self._library_snapshot_state_generation
            route_key = self._library_entry_route_key()
            result = await self._replace_library_canvas_child(
                LibraryNotesCanvas(
                    **self._library_notes_list_canvas_kwargs(),
                    id="library-notes-canvas",
                ),
                generation=generation,
                route_key=route_key,
            )
            if result is LibraryEntryReconcileResult.APPLIED and then is not None:
                then()
            return result
        synced = _sync_library_canvas(
            self,
            "notes",
            then=then,
            allow_screen_fallback=not entry_origin,
        )
        if entry_origin:
            return (
                LibraryEntryReconcileResult.APPLIED
                if synced
                else LibraryEntryReconcileResult.FAILED
            )
        return None

    def defer_initial_note_load(self, note_id: str) -> None:
        """Start a deep-linked note's deadline after the destination paints.

        Args:
            note_id: Exact initial target, valid only while its route remains current.
        """

        route_key = self._library_entry_route_key()

        def load_initial_note() -> None:
            if (
                self.is_mounted
                and self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
                and self._library_entry_route_key() == route_key
                and self._selected_note_id == note_id
                and self._library_notes_view == "editor"
                and self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
                and self._library_note_session.snapshot is None
            ):
                self.run_worker(
                    self._refresh_library_note_detail(note_id, entry_origin=True),
                    exclusive=True,
                    group="library_note_detail",
                )

        self.call_after_refresh(load_initial_note)

    def _begin_library_note_load(
        self,
        note_id: str,
        *,
        entry_origin: bool = False,
        link_origin: tuple[str, str] | None = None,
    ) -> None:
        """Reset presentation, invalidate old work, and start one editor load.

        ``link_origin`` (TASK-34000.28 N-21) is the ``(note_id, title)`` a
        followed link came from; every other open passes none and clears it.
        """
        navigation_generation = self._supersede_library_notes_navigation()
        self._reset_library_note_facts()
        self._notes_state.link_origin = link_origin
        self._library_note_session.close_session()
        self._clear_finished_library_notes_operation()
        self._selected_note_id = note_id
        self._library_notes_view = "editor"
        self._notes_state.clear_vetoed_field()  # TASK-34000.10 fix round 1 (M-6): a mark never crosses notes
        self._library_note_load_state = "loading"
        self._library_note_load_message = ""
        self._library_note_autosave_state = "idle"
        self._library_note_shortcut_status = ""
        self._library_note_confirming_delete = False
        self._library_note_preview = False
        self._library_note_context = False
        self._library_note_delete_origin_context = False
        self._library_note_delete_origin_preview = False
        self._library_note_delete_origin_scroll = None
        self._library_note_editor_armed = False
        self._apply_library_notes_stage_visibility()
        self.run_worker(
            self._refresh_library_note_detail(
                note_id,
                entry_origin=entry_origin,
            ),
            exclusive=True,
            group="library_note_detail",
        )
        self._start_library_note_fact_loads(note_id)
        self.run_worker(
            self._locate_library_notes_tree_target(
                note_id=note_id,
                focus=False,
                navigation_generation=navigation_generation,
            ),
            exclusive=True,
            group="library_notes_locator",
        )
    def _reset_library_note_facts(self) -> None:
        """Forget every per-note fact the previous note left behind.

        TASK-34000.29 (N-26): the one reset for both ways a note opens --
        ``_begin_library_note_load`` and ``LibraryScreen._create_library_
        note`` -- so a created note never shows the last note's "Linked
        from" rows or location, nor its link-back origin (TASK-34000.28).
        """
        self._notes_state.link_origin = None
        self._library_notes_backlinks = ()
        self._library_notes_backlinks_status = "loading"
        self._library_note_location = ("", "", False)
        # Fix round 1 (M-12): the Escape latch is one note's; it does not
        # survive a note switch. Final fix round (M-1): neither does a
        # candidate load still in flight -- the dismiss bumps the generation
        # so an answer landing after the switch never opens the picker on
        # the next note and arms Enter routing there.
        self._library_notes_link_picker_latch = None
        self._dismiss_library_note_link_picker(self._library_note_body_or_none())
    def _start_library_note_fact_loads(self, note_id: str) -> None:
        """Start the backlink and location lookups for the open ``note_id``.

        Both settle through the real queries (TASK-34000.29 N-26): a
        brand-new note can already be linked to by a typed ``[[Title]]``.
        """
        self.run_worker(
            self._load_library_note_backlinks(note_id),
            exclusive=True,
            group="library_note_backlinks",
        )
        self.run_worker(
            self._load_library_note_location(note_id),
            exclusive=True,
            group="library_note_location",
        )
    async def _load_library_note_backlinks(self, note_id: str) -> None:
        """Fill Info's "Linked from" list for one opening note (task-32145).

        Its own worker, not part of the detail load: the detail load owns
        how fast the editor appears, and a bounded containment query over
        note bodies has no business delaying that. The query itself runs in
        a thread inside the service seam.

        Args:
            note_id: The note whose inbound links to list.
        """
        if not note_id:
            return
        service = getattr(self.app_instance, "notes_scope_service", None)
        method = getattr(service, "list_note_backlinks", None)
        rows: Any = ()
        # A lookup that did not answer must not read as "no notes link here
        # yet" -- no service to ask and a raising query are both `failed`.
        status = "ready" if callable(method) else "failed"
        if callable(method):
            try:
                rows = await method(
                    scope="local_note",
                    note_id=note_id,
                    user_id=self._library_notes_user_id(),
                    limit=LIBRARY_NOTE_BACKLINK_DISPLAY_CAP + 1,
                )
            except Exception:  # noqa: BLE001 - one Info panel, never the note
                logger.opt(exception=True).debug(
                    "library_note_backlinks_failed", note_id=note_id
                )
                rows = ()
                status = "failed"
        if note_id != self._selected_note_id or self._library_notes_view != "editor":
            return
        self._library_notes_backlinks = tuple(
            (str(row.get("id") or ""), str(row.get("title") or ""))
            for row in rows or ()
            if str(row.get("id") or "")
        )
        self._library_notes_backlinks_status = status
        self._apply_library_note_presentation_state()
    async def _load_library_note_location(
        self, note_id: str, *, after_save: bool = False
    ) -> None:
        """Answer "where does this note live, and is it in step?" (task-32640).

        Its own worker, like the backlink lookup beside it. The body lives in
        ``library_notes_sync_attention`` (TASK-34000.2), which also says when
        the note's sync folder is held for attention and, after a save, waits
        for the pass that save hinted before it re-reads.
        """
        await notes_sync_attention.load_library_note_location(self, note_id, after_save=after_save)

    @on(Button.Pressed, ".library-note-backlink")
    async def handle_library_note_backlink(self, event: Button.Pressed) -> None:
        """Open the note an Info "Linked from" row names (task-32145).

        The same flush-then-open contract ``handle_library_notes_row`` uses,
        minus the list-only concerns (select mode, the row marker, the tree
        placement): a backlink row is only reachable from an open note's Info
        panel, where none of those apply.

        Args:
            event: Press of one ``.library-note-backlink`` row button.
        """
        event.stop()
        note_id = str(getattr(event.button, "note_id", "") or "")
        if not note_id or self._library_notes_mutation_fenced():
            return
        await self._open_library_note_from_link(note_id, link_origin=True)
    async def _open_library_note_from_link(
        self, note_id: str, *, link_origin: bool
    ) -> None:
        """Flush, then open ``note_id`` -- the backlink, note-link and link-back way.

        TASK-34000.28 (N-21): a followed link records the note it left as the
        new editor's ``‹ <title>`` origin; the ``‹`` control itself opens with
        none, so the way back is one hop. A vetoed flush keeps the user where
        they are.
        """
        note_flush = await self._flush_library_note_save()
        if note_flush.kind is not NoteFlushOutcomeKind.PERMITTED:
            return
        snapshot = self._library_note_session.snapshot
        origin = (
            (snapshot.note_id, snapshot.title or "Untitled")
            if link_origin and snapshot is not None and snapshot.note_id
            else None
        )
        self._library_notes_notice = ""
        self._library_note_pending_blank_gc_id = None
        self._library_note_session_blank_id = None
        self._library_note_title_user_edited = False
        self._begin_library_note_load(note_id, link_origin=origin)
        _sync_library_canvas(self, "notes")
    @on(Button.Pressed, "#library-note-link-back")
    async def handle_library_note_link_back(self, event: Button.Pressed) -> None:
        """Return to the note a followed link came from (TASK-34000.28 N-21).

        Args:
            event: Press of the editor heading's ``‹ <title>`` control.
        """
        event.stop()
        origin = self._notes_state.link_origin
        if origin is None or self._library_notes_mutation_fenced():
            return
        await self._open_library_note_from_link(origin[0], link_origin=False)
    @on(LibraryNoteWorkPane.EditorReady)
    def handle_library_note_work_pane_editor_ready(
        self, event: LibraryNoteWorkPane.EditorReady
    ) -> None:
        """Arm dirty tracking only after the retained editor children mount."""
        event.stop()
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_NOTES
            or self._library_notes_view != "editor"
            or self._library_note_session.snapshot is None
            or self._selected_note_id != self._library_note_session.snapshot.note_id
        ):
            return
        self._arm_library_note_editor()
        if self._library_note_session.untouched_create_token is not None:
            self._focus_library_note_caret_for_create()

    def _focus_library_note_caret_for_create(self) -> None:
        """Land the caret where the latest create asked (TASK-34000.25).

        Every create landed on the title: it is the seed, so it is the
        first thing to type. The Media Reader's Note action already has
        the document's title and opens the body with the source line, so
        it asks for the END of the body instead (``create_caret ==
        "body-end"``). Called from both the create projection and the
        editor-ready hook, which race to focus a control; reading one
        state field keeps them in agreement whichever runs last.
        """
        if self._library_notes_create_caret != "body-end":
            self._focus_library_note_control("#library-note-title")
            return
        try:
            body = self.query_one("#library-note-body", TextArea)
        except (NoMatches, QueryError):
            return
        body.move_cursor(body.document.end)
        body.focus()

    def _start_library_note_from_media_source(
        self, *, title: str, content: str
    ) -> None:
        """Commit and open one note that names a Media item (TASK-34000.25).

        The Media Reader's Note action: the same create seam as Blank note
        and the templates (``_create_library_note`` -- one create token,
        one mutation interlock), with the document's title, the source
        line as the body and the caret after it. NOT a session blank
        (``blank=False``): like a template, the note already carries text
        the user asked for, so an untouched one is kept, not GC'd.
        """
        create_token = self._begin_library_note_create()
        if create_token is None:
            return
        self.run_worker(
            self._create_library_note(
                title=title,
                content=content,
                create_token=create_token,
                caret_at_end=True,
            ),
            exclusive=True,
            group="library_note_mutation",
        )
    def _reset_library_note_editor_state(self) -> None:
        """Clear all in-canvas Library note editor/save state.

        Shared by the Back handler, note-row selection, and rail-row
        selection so every exit from the editor leaves save/autosave/
        conflict tracking in a clean ``idle`` state for the next note.
        """
        self._dispatch_database_note_identity_cleared()
        self._library_note_session.close_session()
        if self._library_notes_view != "import":
            self._library_notes_view = "list"
        self._selected_note_id = ""
        self._notes_state.link_origin = None  # TASK-34000.28: a plain exit
        self._library_note_load_state = "idle"
        self._library_note_load_message = ""
        self._library_note_autosave_state = "idle"
        self._library_note_shortcut_status = ""
        self._notes_state.clear_vetoed_field()  # TASK-34000.10 fix round 1 (M-6)
        self._library_note_confirming_delete = False
        self._library_note_preview = False
        self._library_note_context = False
        self._library_note_delete_origin_context = False
        self._library_note_delete_origin_preview = False
        self._library_note_delete_origin_scroll = None
        self._library_note_editor_armed = False
        # Defense in depth: the normal exit path is ``_flush_library_note_
        # save`` (which GCs a still-pending blank note and clears both
        # flags itself, before this reset ever runs); this catches the
        # other "note is gone" fallback paths that reach this reset
        # without going through that flush first, and every full editor
        # exit generally, so neither flag can outlive the editor session
        # it was armed for.
        self._library_note_pending_blank_gc_id = None
        self._library_note_session_blank_id = None
        # (P0) A full editor reset ends the session the pristine-title
        # marker belonged to; the next note starts untouched again.
        self._library_note_title_user_edited = False
        self._clear_finished_library_notes_operation()
        self._invalidate_library_note_autosave()
    def _clear_finished_library_notes_operation(self) -> bool:
        """Drop a terminal operation status (task-32536 AC#3).

        A note change ends the last action's message -- the next note must
        not open under the previous one's failure. Both note-change paths
        need it: the full editor reset AND ``_begin_library_note_load``,
        which switches notes without resetting (that gap is what carried
        "Use in Console failed" onto the next note in critique #3). A
        RUNNING token (an import in the navigator) keeps its claim.

        Returns:
            Whether an operation was dropped.
        """
        operation = self._library_notes_operation
        if operation is None or operation.running:
            return False
        self._library_notes_operation = None
        return True
    def _invalidate_library_note_autosave(self) -> None:
        """Cancel the debounce and fence off any autosave already queued."""
        self._library_note_autosave_generation += 1
        if self._library_notes_autosave_timer is not None:
            self._library_notes_autosave_timer.stop()
            self._library_notes_autosave_timer = None
    @on(Input.Changed, "#library-note-title")
    def handle_library_note_title_changed(self, event: Input.Changed) -> None:
        """Mark the open note dirty and (re)arm the autosave debounce.

        Args:
            event: Input change event emitted by the editor's title field.
        """
        if (
            self._library_note_presentation_syncing
            or not self._library_note_editor_armed
        ):
            return
        # (P0) Recorded BEFORE (and independently of) the mutate result:
        # the two guards above already exclude every programmatic echo, so
        # reaching this line means the human changed the title widget --
        # even when the resulting string happens to equal the seed and the
        # coordinator reports "no change". A blank-seeded note renders its
        # title Input placeholder-only (empty value, draft still holding
        # the seed), so pasting "Untitled" into it is exactly that case:
        # a real touch that mutate() sees as a no-op. Gating the marker on
        # mutate() therefore left the GC free to destroy the note.
        self._library_note_title_user_edited = True
        if self._library_note_session.mutate(title=event.value):
            self._library_note_pending_blank_gc_id = None
            self._library_note_shortcut_status = ""
            self._notes_state.clear_vetoed_field("title")  # TASK-34000.10 fix round 1 (M-5)
            self._schedule_library_note_autosave()
            self._apply_library_note_presentation_state()
    @on(TextArea.Changed, "#library-note-body")
    def handle_library_note_body_changed(self, event: TextArea.Changed) -> None:
        """Mark the open note dirty and (re)arm the autosave debounce.

        Args:
            event: Text change event emitted by the editor's body ``TextArea``.
        """
        if (
            self._library_note_presentation_syncing
            or not self._library_note_editor_armed
        ):
            return
        if self._library_note_session.mutate(body=event.text_area.text):
            self._library_note_pending_blank_gc_id = None
            self._library_note_shortcut_status = ""
            self._notes_state.clear_vetoed_field("body")  # TASK-34000.10 fix round 1 (M-5)
            self._schedule_library_note_autosave()
            self._apply_library_note_presentation_state()
        # TASK-34000.11 (AC#1): after the draft mutation, never before it --
        # the picker reads the text the session now holds. A typed edit is
        # the ONE thing that opens the picker (final fix round, C-1 (b)).
        self._sync_library_note_link_picker(event.text_area, typed=True)
    @on(TextArea.SelectionChanged, "#library-note-body")
    def handle_library_note_body_selection_changed(
        self, event: TextArea.SelectionChanged
    ) -> None:
        """Keep an OPEN ``[[`` picker in step with the caret (TASK-34000.11).

        An arrow key or a click moves the caret without a ``Changed``. Final
        fix round (C-1 (b)): a caret move never opens a closed picker --
        Home/Right into a stored ``[[Title]](note://id)`` used to open it and
        Enter then rewrote the link to another note. While the picker is
        open (or its first load is in flight) the move re-anchors it, narrows
        it to the text now between ``[[`` and the caret, and closes it once
        the caret leaves the context. With nothing open and nothing in
        flight this is one attribute read per caret move -- no DOM query, no
        line parse (I-1).

        Args:
            event: The body's selection event, which carries the TextArea.
        """
        if (
            self._library_note_presentation_syncing
            or not self._library_note_editor_armed
            or self._library_notes_link_picker_request is None
        ):
            return
        self._sync_library_note_link_picker(event.text_area, typed=False)

    # ------------------------------------------------------------------
    # TASK-34000.11: the ``[[`` link picker, typed-title links, Preview links
    # ------------------------------------------------------------------

    def _library_note_link_picker_or_none(self) -> LibraryNoteLinkPicker | None:
        """The mounted picker, or ``None`` outside the note editor.

        ``query_one`` by id (final fix round, I-1): an id lookup is a dict
        read (0.2 us; 33 us on a miss), where ``self.query(...).first()``
        walked the whole screen DOM (607 us) -- four of those per body
        keystroke made 2.5 ms, picker or no picker.
        """
        try:
            return self.query_one("#library-note-link-picker", LibraryNoteLinkPicker)
        except NoMatches:
            return None

    def _library_note_body_or_none(self) -> NoteEditorTextArea | None:
        try:
            return self.query_one("#library-note-body", NoteEditorTextArea)
        except NoMatches:
            return None

    def _library_note_link_picker_claims_tab(self) -> bool:
        """Whether the open insert-mode picker owns Tab right now.

        The body's Tab is a PRIORITY binding (``_NOTE_FIELD_TAB_BINDINGS``),
        resolved by the App before the key reaches ``NoteEditorTextArea.
        on_key``; the screen's ``check_action`` deactivates ``focus_next``
        on this answer so Tab can accept the highlighted row instead.
        Asked on EVERY Tab anywhere in the Library: with no completion
        requested it answers from one attribute (I-1).
        """
        if self._library_notes_link_picker_request is None:
            return False
        picker = self._library_note_link_picker_or_none()
        body = self._library_note_body_or_none()
        return (
            picker is not None
            and picker.is_open
            # Fix round 2 (R2-2): over a hint row ("No note titled …", "Keep
            # typing…") the body does not intercept Tab either, so the claim
            # must lapse too or Tab did nothing at all.
            and picker.has_rows
            and picker.mode == "insert"
            and body is not None
            and self.focused is body
            # Fix round 5: a Tab right behind a terminal resize (before the
            # screen's batched Resize closed the picker) moves focus as if
            # no picker were open -- the same rule the body's ``on_key``
            # applies to Enter.
            and not body.link_picker_terminal_changed()
        )

    def _close_library_note_link_picker(self, body: NoteEditorTextArea | None) -> None:
        """Hide the picker and forget the completion it was answering.

        ``link_picker_request`` is the one flag the hot paths read (I-1): a
        caret move, a Tab or a resize with it ``None`` costs an attribute
        read and nothing else.
        """
        self._library_notes_link_picker_request = None
        picker = self._library_note_link_picker_or_none()
        if picker is not None:
            picker.hide()
        if body is not None:
            body.link_picker_open = False
            body.link_picker_has_rows = False
            body.link_picker_terminal = None

    def _sync_library_note_link_picker(
        self, body: NoteEditorTextArea | Any, *, typed: bool
    ) -> None:
        """Open, narrow, re-anchor or close the picker for the caret's context.

        ``None`` context -> close (superseding any load in flight, R2-3) and
        clear the Escape latch. A context whose ``start`` equals the latched
        one -> stay closed (the Console rule: Escape keeps the picker away
        until the context changes). A context whose ``start`` differs from
        the one requested -> the old completion ENDED: close it, and only a
        typed edit opens the new one. Otherwise, when ``typed`` or when a
        picker is already open on this context: ask the loader for rows --
        once per distinct ``(start, query)``, so the ``SelectionChanged`` +
        ``Changed`` pair one keystroke posts starts ONE candidate load (I-1,
        M-6) -- and re-anchor the box under the caret.

        Args:
            body: The note body.
            typed: ``True`` from ``TextArea.Changed`` (an edit), ``False``
                from ``SelectionChanged`` (a caret move). Final fix round,
                C-1 (b): only a typed edit opens a closed picker; a caret
                move never does, so Home/Right/Down/Enter over a stored link
                leave it exactly as it was.
        """
        picker = self._library_note_link_picker_or_none()
        if picker is None or not isinstance(body, NoteEditorTextArea):
            return
        if picker.is_open and picker.mode == "follow":
            return
        requested = self._library_notes_link_picker_request
        context = wikilink_completion_context(body.text, body.cursor_location)
        if context is None:
            self._library_notes_link_picker_latch = None
            if requested is not None or picker.is_open:
                # Fix round 2 (R2-3): supersede an in-flight load too, or its
                # answer opened the picker on a line with no ``[[`` (Enter
                # landing between the ``[[Lisb`` sync and its answer). With
                # nothing requested there is nothing to close (I-1).
                self._dismiss_library_note_link_picker(body)
            return
        query, start = context
        if self._library_notes_link_picker_latch == start:
            if requested is not None or picker.is_open:
                self._dismiss_library_note_link_picker(body)
            return
        if requested is not None and requested[0] != start:
            # Another ``[[`` is another completion: the one on show ended.
            self._dismiss_library_note_link_picker(body)
            requested = None
        if requested is None and not typed:
            return
        if requested == (start, query):
            # The same completion this keystroke already asked for (or the
            # rows on show answer): re-anchor only.
            if picker.is_open:
                self._anchor_library_note_link_picker(picker, body)
            return
        # Fix round 1 (M-12): a DIFFERENT context clears the latch (another
        # line, a fresh ``[[``); it used to clear only when no context was
        # left, so Escape on line 0 kept the picker shut on line 1.
        self._library_notes_link_picker_latch = None
        self._library_notes_link_picker_generation += 1
        generation = self._library_notes_link_picker_generation
        self._library_notes_link_picker_request = (start, query)
        # A held accept belongs to the context it was pressed in (I-2).
        picker.accept_pending_for = None
        if picker.is_open:
            self._anchor_library_note_link_picker(picker, body)
        self.run_worker(
            self._load_library_note_link_candidates(query, generation),
            exclusive=True,
            group="library_note_link_picker",
        )

    @staticmethod
    def _library_note_caret_cell(body: NoteEditorTextArea) -> tuple[int, int] | None:
        """The caret's screen cell, or ``None`` when it is not visible inside
        the body's content region (scrolled off, or off the screen) -- the
        R3-2 rule: a picker is never anchored to a caret the user cannot see.
        """
        try:
            offset = body.cursor_screen_offset
            content = body.content_region
        except Exception:  # noqa: BLE001 - a detached body has no screen cell
            return None
        x, y = int(offset.x), int(offset.y)
        if not (content.y <= y < content.bottom and content.x <= x <= content.right):
            return None
        return (x, y)

    def _dismiss_library_note_link_picker(self, body: NoteEditorTextArea | None) -> None:
        """Close the picker and supersede any load in flight (R3-2, R4-3,
        fix round 5): the one close path for a caret the user cannot see
        and for a resize."""
        self._library_notes_link_picker_generation += 1
        self._close_library_note_link_picker(body)

    def _anchor_library_note_link_picker(
        self, picker: LibraryNoteLinkPicker, body: NoteEditorTextArea
    ) -> None:
        """Put the picker's top-left under the caret, inside the editor pane,
        or close it when the caret is not visible (R3-2)."""
        try:
            pane = self.query_one("#library-note-editor-region")
        except NoMatches:
            pane = body
        cell = self._library_note_caret_cell(body)
        if cell is None:
            self._dismiss_library_note_link_picker(body)
            return
        picker.reposition(
            pane,
            cell=cell,
            cell_provider=lambda: self._library_note_caret_cell(body),
            # Fix round 4 (R4-3): the picker's own re-anchor pass closes
            # through here too, never by hiding itself.
            on_caret_lost=lambda: self._dismiss_library_note_link_picker(body),
        )

    def close_library_note_link_picker_on_resize(self) -> None:
        """Close the open INSERT picker on the screen's ``Resize`` (fix round 5).

        A terminal resize moves the caret on screen and restages the Notes
        layout over several refreshes; keeping a completion box alive
        through that took four rounds of timing machinery (settle chains,
        a veil, a wall-clock floor) that froze the UI and let keys fall
        through. The durable rule: a resize closes the picker, through the
        one close path (generation bump, the body's routing flags reset),
        before any frame paints the box detached from the caret. Nothing is
        inserted; a key after the close is the editor's own. The user
        reopens it by typing within the ``[[`` context, as after Escape (no
        latch is set; a caret move alone never opens it, C-1 (b)). The
        follow-mode picker is anchored to the Preview region, not a caret,
        and keeps re-anchoring (R3-4).

        Called on EVERY Library resize frame. With no completion requested
        it is two attribute reads and no DOM query (I-1); with one it is an
        id lookup, and a closed picker is not touched.
        """
        if (
            not self._library_note_editor_armed
            or self._library_notes_link_picker_request is None
        ):
            return
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open or picker.mode != "insert":
            return
        self._dismiss_library_note_link_picker(self._library_note_body_or_none())

    def _reanchor_library_note_link_picker(self, body: NoteEditorTextArea) -> None:
        """Re-anchor the open insert-mode picker after a body scroll.

        Fix round 3 (R3-3): the user's scroll is honoured -- the picker
        follows the caret while the caret row is still on the body and
        closes once it is not. One anchor pass per refresh.
        """
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open or picker.mode != "insert":
            return
        self._anchor_library_note_link_picker(picker, body)

    async def _load_library_note_link_candidates(self, query: str, generation: int) -> None:
        """Ask the service for the rows and show them -- unless superseded.

        Args:
            query: The text typed after ``[[`` (may be empty).
            generation: The picker generation this load belongs to; a load
                for an older generation is dropped on arrival.
        """
        service = getattr(self.app_instance, "notes_scope_service", None)
        method = getattr(service, "list_note_link_candidates", None)
        snapshot = self._library_note_session.snapshot
        open_note_id = snapshot.note_id if snapshot is not None else ""
        rows: Any = []
        # Fix round 1 (M-6): a one-character query is matched whole by Task
        # 3's rule, so it finds nothing by design -- ask for more instead of
        # claiming "No note titled". No SQL runs for it.
        short_query = 0 < len(query.strip()) < LIBRARY_NOTE_LINK_PICKER_MIN_QUERY
        if callable(method) and not short_query:
            try:
                rows = await method(
                    scope="local_note",
                    query=query,
                    exclude_note_id=open_note_id or "",
                    user_id=self._library_notes_user_id(),
                    limit=LIBRARY_NOTE_LINK_PICKER_ROWS,
                )
            except Exception:  # noqa: BLE001 - one picker, never the note
                # The typed query is user content: not logged (TASK-15103).
                logger.opt(exception=True).debug("library_note_link_candidates_failed")
                rows = []
        if generation != self._library_notes_link_picker_generation:
            return
        picker = self._library_note_link_picker_or_none()
        body = self._library_note_body_or_none()
        if picker is None or body is None:
            return
        candidates = [
            LinkCandidate(str(row.get("id") or ""), str(row.get("title") or ""))
            for row in rows or ()
            if str(row.get("id") or "")
        ]
        empty_text = "Keep typing…" if short_query else f"No note titled “{query}”"
        picker.show_candidates(
            candidates, mode="insert", empty_text=empty_text, generation=generation
        )
        self._anchor_library_note_link_picker(picker, body)
        body.link_picker_open = picker.is_open
        body.link_picker_has_rows = picker.has_rows
        # Fix round 5: the terminal size the rows are laid out for.
        body.link_picker_terminal = tuple(self.app.size) if picker.is_open else None
        if picker.accept_pending_for == generation:
            # I-2: Enter arrived while this load was in flight; it was held
            # rather than accepting the previous query's rows. Fix round 2
            # (R2-4): with NO rows the hold is simply dropped -- the picker
            # stays open on the "No note titled …" hint so the user can see
            # why nothing was inserted (and no newline for that Enter).
            picker.accept_pending_for = None
            if picker.has_rows:
                self._accept_library_note_link_picker(body)

    def handle_library_note_link_picker_key(
        self, message: NoteEditorTextArea.LinkPickerKey
    ) -> None:
        """Route one of the picker's keys (ADR-299: routed, not bound).

        Args:
            message: The key the body intercepted while the picker was open.
        """
        message.stop()
        body = message.text_area
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open:
            body.link_picker_open = False
            return
        key = message.key
        if key == "scroll":
            # Fix round 3 (R3-3): follow the caret, or close once it is off.
            self._reanchor_library_note_link_picker(body)
        elif key == "resize":
            # Fix round 5: the body's own resize (a pane toggle; a terminal
            # resize already closed the picker on the screen's Resize) or a
            # key that outran the screen's batched Resize -- either way the
            # rows are laid out for geometry that is gone. Close; nothing
            # is inserted.
            self._dismiss_library_note_link_picker(body)
        elif key == "blur":
            # Fix round 1 (M-4): the focus left the body.
            self._library_notes_link_picker_generation += 1
            self._close_library_note_link_picker(body)
        elif key in {"up", "down"}:
            if picker.generation != self._library_notes_link_picker_generation:
                # Fix round 2 (R2-1): a move over STALE rows. The user is
                # not seeing the set the next answer brings, so any accept
                # held across it is cancelled rather than landing on row 0.
                picker.moved_on_stale = True
                picker.accept_pending_for = None
            picker.move_highlight(-1 if key == "up" else 1)
        elif key in {"enter", "tab"}:
            self._accept_library_note_link_picker(body)
        elif key == "escape":
            # AC#1: the typed text stays exactly as it was, and the picker
            # does not come back until the context changes.
            context = wikilink_completion_context(body.text, body.cursor_location)
            self._library_notes_link_picker_latch = context[1] if context else None
            self._library_notes_link_picker_generation += 1
            self._close_library_note_link_picker(body)

    def _accept_library_note_link_picker(self, body: NoteEditorTextArea) -> None:
        """Insert the highlighted note as a stored link, through the widget.

        ``TextArea.replace`` fires ``TextArea.Changed``, so the existing
        mutate -> autosave path is the only writer (ADR-293): the edge is
        recorded by ``replace_note_links`` on save.
        """
        picker = self._library_note_link_picker_or_none()
        if picker is None:
            return
        current = self._library_notes_link_picker_generation
        if picker.generation != current:
            # I-2: the rows on show answered an OLDER query -- never insert
            # a stale row (the probe inserted "Burst 0" for "Lisb"+Enter and
            # autosave recorded a wrong backlink). Hold the accept; the
            # loader honours it when the current answer lands -- unless a
            # highlight move happened over the stale rows (R2-1): then the
            # user chose a row in a set that is about to change, so nothing
            # is held and the fresh rows simply show.
            picker.accept_pending_for = None if picker.moved_on_stale else current
            return
        candidate = picker.accept_selected()
        context = wikilink_completion_context(body.text, body.cursor_location)
        if candidate is None or context is None:
            self._close_library_note_link_picker(body)
            return
        _query, start = context
        insert = stored_note_link(candidate.title, candidate.note_id)
        # The replacement ends at the caret. A caret inside a CLOSED link
        # (``[[Lisb]]``, ``[[Lis|alias]]``) is no completion at all since the
        # final fix round (C-1 (a)), so fix round 1's "consume the ``]]``
        # right after the caret" path (M-11) had no typed path left to it
        # and is gone with the alias-drop case (M-5).
        result = body.replace(
            insert, start, body.cursor_location, maintain_selection_offset=False
        )
        body.move_cursor(result.end_location)
        self._library_notes_link_picker_latch = None
        self._library_notes_link_picker_generation += 1
        self._close_library_note_link_picker(body)

    def handle_library_note_link_picker_selected(self, event: Any) -> None:
        """A mouse click on a picker row accepts it (fix round 1, M-11).

        Args:
            event: ``OptionList.OptionSelected`` from the picker's list.
        """
        event.stop()
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open or not picker.has_rows:
            return
        index = int(getattr(event, "option_index", 0) or 0)
        if picker.mode == "follow":
            # Fix round 3 (R3-1): no load is ever in flight for the follow
            # picker -- its rows are the note's own links -- so the
            # stale-row guard below is INSERT mode's alone (it used to run
            # first and swallow every follow-row click once the controller
            # generation was non-zero).
            picker.query_one(OptionList).highlighted = index
            self.handle_library_note_follow_picker_key("enter")
            return
        if picker.generation != self._library_notes_link_picker_generation:
            # Fix round 2 (R2-1): the clicked row belongs to a set a load in
            # flight is about to replace -- nothing is inserted.
            return
        picker.query_one(OptionList).highlighted = index
        body = self._library_note_body_or_none()
        if body is not None:
            self._accept_library_note_link_picker(body)

    def _library_note_preview_links(self) -> tuple[tuple[str, str], ...]:
        """``(label, note_id)`` for the open note's stored links, Preview only."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None or not self._library_note_preview:
            return ()
        return note_link_entries(snapshot.body)

    async def handle_library_note_preview_link(self, event: Any) -> None:
        """Preview's link policy (AC#3): nothing is handed to the OS blindly.

        A ``note://<id>`` link opens that note in the editor; a clean
        ``http(s)`` url (the scheme read case-insensitively) opens the system
        browser through the app's own thread worker with a notice (the
        Settings About policy, ``_handle_about_link``); a scheme-less href
        with no host (``#heading``, a relative path) points nowhere Chatbook
        can open and says so; any other scheme, and an http(s) url carrying
        whitespace or control characters, is refused with a notice. The
        rules are ``Notes/note_link_policy`` (pure, pinned in the PR lane).
        ``app.open_url`` is never called.

        Args:
            event: ``Markdown.LinkClicked`` from ``#library-note-preview-body``.
        """
        event.stop()
        href = str(getattr(event, "href", "") or "").strip()
        shown = link_notice_text(href)
        kind = link_kind(href)
        if kind == "note":
            await self._open_library_note_link_target(href[len("note://") :].strip())
            return
        if kind == "no_target":
            self.app.notify(
                "This link doesn't point anywhere Chatbook can open"
                + (f": {shown}" if shown else "."),
                severity="warning",
                timeout=6,
                markup=False,
            )
            return
        if kind == "http":
            import webbrowser  # noqa: PLC0415 -- lazy, as the Settings policy does

            # OS spawn off the UI thread (TASK-34937's rule).
            self.run_worker(
                partial(webbrowser.open, href),
                thread=True,
                exit_on_error=False,
                name="open-link",
            )
            self.app.notify(f"Opened in browser: {shown}", timeout=4, markup=False)
            return
        self.app.notify(
            f"Link not opened (unsupported scheme): {shown}",
            severity="warning",
            timeout=6,
            markup=False,
        )

    async def _open_library_note_link_target(self, note_id: str) -> None:
        """Open the note a Preview link names, the backlink-row way.

        The target is resolved through the Library database, never a
        filesystem path. A missing or deleted target is refused with a
        notice; a link to the open note itself says so.

        Args:
            note_id: The ``note://`` target.
        """
        self._close_library_note_link_picker(self._library_note_body_or_none())
        snapshot = self._library_note_session.snapshot
        if not note_id:
            self.app.notify(
                "That note isn't in the Library — it may have been deleted.",
                severity="warning",
                timeout=6,
                markup=False,
            )
            return
        if snapshot is not None and snapshot.note_id == note_id:
            self.app.notify(
                "This link points at the note you are reading.", timeout=4, markup=False
            )
            return
        service = getattr(self.app_instance, "notes_service", None)
        reader = getattr(service, "get_note_by_id", None)
        row: Any = None
        if callable(reader):
            from ...Backup_Recovery.participants import run_finite_local_worker

            try:
                # TASK-34100.16.1 review: a bare executor read kept its storage
                # lease, so Create backup after following a link timed out.
                row = await asyncio.to_thread(
                    run_finite_local_worker,
                    reader,
                    self._library_notes_user_id(),
                    note_id,
                )
            except Exception:  # noqa: BLE001 - refuse, never crash the screen
                # The target is author-written href text (final fix round,
                # M-4): the log carries a short fingerprint of it, never the
                # text itself (TASK-15103).
                logger.opt(exception=True).debug(
                    "library_note_link_target_read_failed",
                    target=hashlib.sha256(note_id.encode("utf-8")).hexdigest()[:12],
                )
                row = None
        if not row or (isinstance(row, dict) and row.get("deleted")):
            self.app.notify(
                "That note isn't in the Library — it may have been deleted.",
                severity="warning",
                timeout=6,
                markup=False,
            )
            return
        if self._library_notes_mutation_fenced():
            return
        await self._open_library_note_from_link(note_id, link_origin=True)

    async def action_library_note_preview_follow_link(self) -> None:
        """Enter on the focused Preview: follow the one link, or list them."""
        links = self._library_note_preview_links()
        if not links:
            return
        if len(links) == 1:
            await self._open_library_note_link_target(links[0][1])
            return
        picker = self._library_note_link_picker_or_none()
        if picker is None:
            return
        try:
            region = self.query_one("#library-note-preview-region")
        except NoMatches:
            return
        picker.show_candidates(
            [LinkCandidate(note_id, label) for label, note_id in links],
            mode="follow",
            # An honest stamp (R3-1): these rows are the note's own links,
            # never a query's answer, so they are current by definition.
            generation=self._library_notes_link_picker_generation,
        )
        picker.reposition(region)

    def library_note_follow_picker_claims(self, key: str) -> bool:
        """Whether the open follow-mode picker owns ``key`` (screen ``on_key``).

        Asked on EVERY key the Library sees (I-1): outside Preview, where no
        follow picker can be open, it answers from one attribute; inside,
        the picker is one id lookup away.
        """
        if not self._library_note_preview or key not in NoteEditorTextArea.LINK_PICKER_KEYS:
            return False
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open or picker.mode != "follow":
            return False
        focused = self.focused
        if getattr(focused, "id", None) != "library-note-preview-region":
            return False
        return key in NoteEditorTextArea.LINK_PICKER_KEYS

    def handle_library_note_follow_picker_key(self, key: str) -> None:
        """Route Up/Down/Enter/Escape to the follow-mode picker.

        Synchronous (fix round 1, I-1): every key used to go through one
        exclusive worker, so an Enter arriving in the same read as a Down
        cancelled the Down and opened the FIRST link. Only the open itself
        is async now, started after the row is taken and the picker hidden.
        """
        picker = self._library_note_link_picker_or_none()
        if picker is None or not picker.is_open:
            return
        if key == "up":
            picker.move_highlight(-1)
        elif key == "down":
            picker.move_highlight(1)
        elif key in {"enter", "tab"}:
            candidate = picker.accept_selected()
            picker.hide()
            if candidate is not None:
                self.run_worker(
                    self._open_library_note_link_target(candidate.note_id),
                    exclusive=True,
                    group="library_note_link_follow",
                )
        elif key == "escape":
            picker.hide()
    @on(Input.Changed, "#library-note-keywords")
    def handle_library_note_keywords_changed(self, event: Input.Changed) -> None:
        """Mark the open note dirty and (re)arm the autosave debounce.

        Args:
            event: Input change event emitted by the editor's keywords field.
        """
        if (
            self._library_note_presentation_syncing
            or not self._library_note_editor_armed
        ):
            return
        if self._library_note_session.mutate(keywords_text=event.value):
            self._library_note_pending_blank_gc_id = None
            self._library_note_shortcut_status = ""
            self._notes_state.clear_vetoed_field("keywords")  # TASK-34000.10 fix round 1 (M-5)
            self._schedule_library_note_autosave()
            self._apply_library_note_presentation_state()
    @on(Input.Changed, "#library-note-context-keywords")
    def handle_library_note_context_keywords_changed(
        self, event: Input.Changed
    ) -> None:
        """Mutate the canonical keyword draft from the Context properties field."""
        if (
            self._library_note_presentation_syncing
            or not self._library_note_editor_armed
        ):
            return
        if self._library_note_session.mutate(keywords_text=event.value):
            # PR #2547 review (Qodo finding 5): the sibling wide-keywords
            # handler above clears this before scheduling autosave; this
            # handler didn't, so a keyword typed only through Info could
            # autosave while the status kept claiming "Draft — not saved
            # yet" (``_library_note_is_pending_blank`` stayed true).
            self._library_note_pending_blank_gc_id = None
            self._library_note_shortcut_status = ""
            self._notes_state.clear_vetoed_field("keywords")  # TASK-34000.10 fix round 1 (M-5)
            self._schedule_library_note_autosave()
            self._apply_library_note_presentation_state()
    def _fire_library_note_autosave(self, generation: int) -> None:
        """Debounce-timer callback: kick the actual autosave worker."""
        if generation != self._library_note_autosave_generation:
            return
        self._library_notes_autosave_timer = None
        if not self._library_note_dirty:
            return
        self.run_worker(
            self._save_library_note(
                explicit=False,
                autosave_generation=generation,
            ),
            exclusive=True,
            group="library_note_save",
        )
    @on(Button.Pressed, "#library-note-save")
    def handle_library_note_save(self, event: Button.Pressed) -> None:
        """Explicitly save the open note, bypassing the autosave debounce."""
        event.stop()
        self._begin_library_note_explicit_save()

    def _begin_library_note_explicit_save(self) -> None:
        """The Save button's commit, event-free; Ctrl+S runs exactly this
        (TASK-34000.40 N-33, ADR-299 rule (a))."""
        # LIB-14: an explicit Save is the user's own deliberate "keep it"
        # act, even if the note is still blank -- never GC a note the user
        # just told the app to save (unlike autosave, which is not a
        # deliberate signal -- see ``_library_note_session_blank_id``'s
        # docstring for why autosave alone must NOT clear it).
        self._library_note_pending_blank_gc_id = None
        self._library_note_session_blank_id = None
        self._invalidate_library_note_autosave()
        self.run_worker(
            self._save_library_note(explicit=True),
            exclusive=True,
            group="library_note_save",
        )
    def _library_note_meta_base_state(self) -> LibraryNoteEditorState | None:
        """The Created/Modified/version facts, as line AND labelled pairs.

        task-32642: Info lays the same facts out as rows, so both shapes come
        out of one ``build_library_note_editor_state`` call rather than two
        readings of the note.
        """
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            return None
        return build_library_note_editor_state(
            {
                "id": snapshot.note_id,
                "version": snapshot.version,
                "created_at": snapshot.baseline.created_at,
                "last_modified": snapshot.baseline.modified_at,
            }
        )

    def _library_note_meta_base_line(self) -> str:
        """The static Created/Modified/version portion of the meta line."""
        base = self._library_note_meta_base_state()
        return "" if base is None else base.meta_line
    def _update_library_note_meta_static(self, *, content: str) -> None:
        """Synchronize persistent metadata and status without recomposition.

        Args:
            content: Compatibility input from save callers. Canonical content
                is read from the coordinator snapshot.
        """
        del content
        self._apply_library_note_presentation_state()
    def _focus_library_note_validation_field(self, field: str) -> None:
        """Restore keyboard focus to the field named by a validation veto."""
        selector = {
            "title": "#library-note-title",
            "body": "#library-note-body",
            "keywords": "#library-note-context-keywords",
        }.get(field)
        if selector is None or not self.is_mounted:
            return

        def focus_field() -> None:
            try:
                self.query_one(selector).focus()
            except (NoMatches, QueryError):
                return

        self.call_after_refresh(focus_field)
    def _route_library_note_validation_field(self, field: str) -> None:
        """Expose the region that owns a vetoed field without recomposing."""
        if field in {"title", "body"}:
            self._library_note_preview = False
            self._library_note_context = False
        elif field == "keywords":
            # Keywords now belong to Info -> Properties at every width.
            # Route there before focusing so validation never targets the
            # retained-but-hidden legacy inline field.
            self._library_note_context = True
    def _focus_library_note_conflict_callout(self) -> None:
        """Move keyboard focus to the explanatory conflict callout."""
        try:
            callout = self.query_one("#library-note-conflict-copy", Static)
        except (NoMatches, QueryError):
            return
        callout.can_focus = True
        callout.focus()
    def _apply_library_note_saved_presentation(
        self,
        outcome: NoteSaveOutcome,
    ) -> None:
        """Present saved only when the outcome still covers the latest draft."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None or snapshot.note_id != self._selected_note_id:
            return
        if outcome.kind is NoteSaveOutcomeKind.SAVED:
            renamed = bool(self._patch_library_note_list_from_session())
            if renamed and self.is_mounted:
                # task-32616 AC#1 (A caps 06/07, B cap 58): patching the list
                # CACHES is not painting the list. Until this sync the only
                # durable artefact on screen -- the row beside the editor --
                # still read "Untitled · now" while the editor's own heading
                # read the new title and its status read "Saved 22:50": the
                # screen answering "is my writing safe" two ways at once, at
                # the moment a first-timer checks.
                #
                # The task-32062 focus guard is NOT weakened by this (AC#2).
                # It lives in ``LibraryNotesCanvas.sync_state`` and is
                # measured per canvas, so the WORK pane still skips its
                # rebuild while the reader's hands are in the title or body;
                # the Items pane beside it is a sibling canvas, recomposes as
                # it already does for every other sync, and ``canvas_sync``'s
                # ``notes_editor_owned`` branch restores its scroll offset
                # without touching focus.
                #
                # Gated on a genuine rename, not on every save: a body-only
                # autosave changes no row label, and repainting a 54-note
                # tree on each debounce tick would buy nothing.
                _sync_library_canvas(self, "notes")
            # task-32536 AC#3: a successful save ends a failed operation's
            # message -- "Saved" and "Can't use this note…" cannot both be
            # the truth of one status line.
            operation = self._library_notes_operation
            if operation is not None and operation.phase == "failed":
                self._library_notes_operation = None
                if self.is_mounted:
                    self._apply_library_note_presentation_state()
            # task-32640 AC#4: a save of a bound note is what makes lasting
            # sync write the file (task-32604's `note_changed` seam), so the
            # header's "file written" is stale the moment this returns. Ask
            # again rather than keep what the note looked like when it
            # opened. The write is a hinted pass, not a synchronous one --
            # this re-read races it, and the line lands on the pass after
            # the one that reaches disk.
            if self.is_mounted:
                self.run_worker(
                    self._load_library_note_location(
                        snapshot.note_id, after_save=True
                    ),
                    exclusive=True,
                    group="library_note_location",
                )
        self._notes_state.clear_vetoed_field()  # TASK-34000.10: a landed save ends any mark
        is_current_clean_revision = (
            not snapshot.dirty
            and outcome.revision is not None
            and outcome.revision == snapshot.saved_revision
        )
        self._library_note_autosave_state = (
            "saved" if is_current_clean_revision else "idle"
        )
        self._update_library_note_meta_static(content=snapshot.body)
    def _apply_library_note_save_outcome(
        self, outcome: NoteSaveOutcome, *, explicit: bool = False
    ) -> None:
        """Translate one typed coordinator save outcome into screen presentation.

        ``explicit``: a Save press or Ctrl+S asked, not the autosave. Only
        that request is answered "Saved — no changes." (review R1 N-3).
        """
        snapshot = self._library_note_session.snapshot
        if outcome.kind is NoteSaveOutcomeKind.STALE or snapshot is None:
            return
        if snapshot.note_id != self._selected_note_id:
            return
        if outcome.kind in {
            NoteSaveOutcomeKind.SAVED,
            NoteSaveOutcomeKind.ACKNOWLEDGED,
        }:
            acknowledged = explicit and outcome.kind is NoteSaveOutcomeKind.ACKNOWLEDGED
            if acknowledged and outcome.message:
                # TASK-34000.40 ruling T9-g: a Save (press or Ctrl+S) with
                # nothing unsaved says so on the status line, no toast. An
                # autosave can reach ACKNOWLEDGED only by racing a save that
                # landed first; it says nothing (review R1 N-3).
                self._library_note_shortcut_status = outcome.message
            self._apply_library_note_saved_presentation(outcome)
            if acknowledged and self.is_mounted:
                self._apply_library_note_presentation_state()
            return
        if outcome.kind is NoteSaveOutcomeKind.CONFLICTED:
            self._library_note_autosave_state = "conflict"
            self._notes_state.clear_vetoed_field()  # TASK-34000.10: a conflict replaces the veto
            self._library_note_preview = False
            self._library_note_context = False
            self._invalidate_library_note_autosave()
            if self.is_mounted:
                self._apply_library_note_presentation_state()
                self.call_after_refresh(self._focus_library_note_conflict_callout)
            return
        self._library_note_autosave_state = (
            "validation"
            if outcome.kind is NoteSaveOutcomeKind.VALIDATION_VETO
            else "error"
        )
        validation_field = outcome.veto.field if outcome.veto is not None else ""
        self._notes_state.mark_vetoed_field(  # TASK-34000.10: the mark
            validation_field, outcome.veto.message if outcome.veto is not None else ""
        )
        if outcome.kind is NoteSaveOutcomeKind.VALIDATION_VETO:
            self._route_library_note_validation_field(validation_field)
        elif self._library_note_preview:
            self._library_note_preview = False
        self._update_library_note_meta_static(content=snapshot.body)
        self._focus_library_note_validation_field(validation_field)
    async def _gc_pending_blank_note(self) -> None:
        """Delete this session's now-empty "Blank note" row before it is left behind (LIB-14).

        "Blank note" still commits its DB row immediately on click (the
        create-note seam has no create-on-first-edit branch -- see the
        AC#5 decision recorded on task-2858); this is the smaller-diff
        alternative the task allows instead: whenever the editor is left
        with this session's blank note in an effectively-empty final state
        (title/body/keywords all blank -- see the caller,
        ``_flush_library_note_save``, which covers both "never touched"
        and "typed then deleted everything"), the row is quietly removed
        here rather than surviving as a permanent literal "Untitled" row
        the user has to find and delete by hand.

        Reads ``_library_note_session_blank_id`` (not the narrower,
        edit-cleared ``_library_note_pending_blank_gc_id``) so this still
        fires after the note was typed into and then emptied out again --
        which, unlike the "never touched" case, may well have gone
        through one or more real autosaves in between (deliberately: see
        that flag's own docstring on why autosave alone must not exempt a
        session blank from GC). Each of those autosaves bumps the row's
        real DB version, so the delete below sends
        ``self._library_note_version`` (the screen's own up-to-date
        tracking of it, updated by every successful save) rather than a
        hardcoded 1 -- an earlier version of this fix hardcoded 1 and the
        delete silently failed on a version mismatch whenever a
        mid-session autosave had already bumped the row past v1 (found by
        the dedicated autosave-then-empty test). Falls back to 1 only for
        the genuinely-never-saved case, where ``_library_note_version`` is
        still ``None``. Best-effort: any failure (including a version
        conflict from a still-possible concurrent EXTERNAL change) is
        swallowed -- GC must never block the exit it runs inside, and the
        worst case on failure is the pre-existing behavior (the row
        survives), not a new regression. On success, patches the same cached
        Notes rows/count used by visible Delete, Undo, and Create while their
        one shared mutation interlock is held.

        Also clears ``_library_note_dirty`` unconditionally (review round
        1 fix): the caller, ``_flush_library_note_save``, is reached via
        the "typed then deleted everything" path with ``_library_note_
        dirty`` still ``True`` -- every exit seam (e.g.
        ``_exit_library_note_editor_guarded``) vetoes on that flag, so
        without clearing it here a successful GC would still leave the
        editor stuck open. Cleared regardless of whether the delete call
        itself succeeds, matching "GC must never block the exit it runs
        inside": on the rare failure path the row survives with its
        pre-exit content (the emptied edit is not separately persisted
        either), but the user is never trapped in the editor over it.
        """
        note_id = self._library_note_session_blank_id
        # The row's current version -- NOT hardcoded to 1 -- since a
        # mid-session autosave (deliberately still possible before GC;
        # see the docstring above) may already have bumped it past its
        # initial create-time version.
        current_version = self._library_note_version or 1
        self._library_note_session_blank_id = None
        self._library_note_pending_blank_gc_id = None
        if not note_id or self._library_notes_mutation_in_flight:
            return
        self._library_notes_mutation_in_flight = True
        service = getattr(self.app_instance, "notes_scope_service", None)
        delete_note = getattr(service, "delete_note", None)
        if not callable(delete_note):
            LibraryNotesController._release_library_notes_mutation(self)
            return
        try:
            deleted = await self._run_library_service_call(
                delete_note,
                scope="local_note",
                note_id=note_id,
                version=current_version,
                user_id=self._library_notes_user_id(),
                isolate_in_worker=True,
            )
            if deleted:
                self._remove_library_note_source_record(note_id)
                # task-32556 AC#2: the list is projected from the paged
                # folder tree, not from these flat source records, and the
                # create this GC undoes reconciled the row INTO that tree
                # (``_create_library_note``'s "note_create"). Without the
                # matching "note_delete" the discarded note kept painting as
                # an "Untitled · now" row -- a row whose database record is
                # already deleted=1 -- until the next full tree reload. Same
                # seam the visible Delete commits through.
                await self._reconcile_library_notes_tree_mutation(
                    "note_delete",
                    {"note_id": note_id},
                    before=None,
                    result=True,
                )
        except Exception:
            logger.opt(exception=True).debug(
                f"Could not GC untouched blank note {note_id!r}; leaving it in place."
            )
            return
        finally:
            LibraryNotesController._release_library_notes_mutation(self)
    async def _resolve_library_note_conflict(self, *, overwrite: bool) -> None:
        """Resolve a conflict through the coordinator's token-gated action.

        Args:
            overwrite: ``True`` for Overwrite, ``False`` for Reload.
        """
        self._library_note_shortcut_status = ""
        action = ConflictAction.OVERWRITE if overwrite else ConflictAction.RELOAD
        operation = asyncio.create_task(
            self._library_note_session.resolve_conflict(action)
        )
        try:
            # Let the coordinator atomically claim its conflict token before
            # reflecting the running state. The operation's first service
            # boundary yields here; a synchronous rejection/finish needs no
            # intermediate presentation.
            await asyncio.sleep(0)
            if self._library_note_session.conflict_resolution_running:
                self._apply_library_note_presentation_state()
            outcome = await operation
        except asyncio.CancelledError:
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
            raise
        if outcome.kind in {
            ConflictOutcomeKind.STALE,
            ConflictOutcomeKind.ALREADY_RUNNING,
            ConflictOutcomeKind.NOT_IN_CONFLICT,
        }:
            return
        if outcome.kind is ConflictOutcomeKind.MISSING and not overwrite:
            self._dispatch_database_note_identity_cleared()
            self._reset_library_note_editor_state()
            self._notify_library_note_missing_warning()
            self._refresh_local_source_snapshot()
            if self.is_mounted:
                _sync_library_canvas(self, "notes")
            return
        snapshot = self._library_note_session.snapshot
        validation_field = ""
        if outcome.kind is ConflictOutcomeKind.OVERWRITTEN:
            if outcome.save_outcome is not None:
                self._apply_library_note_saved_presentation(outcome.save_outcome)
        elif outcome.kind is ConflictOutcomeKind.RELOADED:
            self._library_note_autosave_state = "idle"
        elif outcome.kind in {
            ConflictOutcomeKind.RENEWED_CONFLICT,
            ConflictOutcomeKind.DRAFT_CHANGED,
            ConflictOutcomeKind.MISSING,
        }:
            self._library_note_autosave_state = "conflict"
        elif outcome.kind is ConflictOutcomeKind.FAILED:
            self._library_note_autosave_state = (
                "conflict" if snapshot is not None and snapshot.in_conflict else "error"
            )
        elif outcome.kind is ConflictOutcomeKind.VALIDATION_VETO:
            self._library_note_autosave_state = "validation"
            if (
                outcome.save_outcome is not None
                and outcome.save_outcome.veto is not None
            ):
                validation_field = outcome.save_outcome.veto.field
                self._notes_state.mark_vetoed_field(  # TASK-34000.10
                    validation_field, outcome.save_outcome.veto.message
                )
        self._library_note_preview = False
        self._library_note_context = False
        if outcome.kind is ConflictOutcomeKind.VALIDATION_VETO:
            self._route_library_note_validation_field(validation_field)
        if self.is_mounted:
            self._apply_library_note_presentation_state()
            if snapshot is not None and snapshot.in_conflict:
                self.call_after_refresh(self._focus_library_note_conflict_callout)
            elif validation_field:
                self._focus_library_note_validation_field(validation_field)
            else:  # TASK-40295: the hidden callout took focus with it.
                self._focus_library_note_validation_field("body")
    @on(Button.Pressed, "#library-note-conflict-overwrite")
    def handle_library_note_conflict_overwrite(self, event: Button.Pressed) -> None:
        """Resolve a shown save conflict by re-saving the kept local edits.

        Args:
            event: Button press event emitted by the conflict UI's
                "Overwrite" action.
        """
        event.stop()
        self.run_worker(
            self._resolve_library_note_conflict(overwrite=True),
            group="library_note_conflict",
        )
    @on(Button.Pressed, "#library-note-conflict-reload")
    def handle_library_note_conflict_reload(self, event: Button.Pressed) -> None:
        """Resolve a shown save conflict by discarding local edits and reloading.

        Args:
            event: Button press event emitted by the conflict UI's
                "Reload" action.
        """
        event.stop()
        self.run_worker(
            self._resolve_library_note_conflict(overwrite=False),
            group="library_note_conflict",
        )
    def _read_library_note_editor_fields(self) -> tuple[str, str, str] | None:
        """Project canonical draft fields for non-persistence utilities.

        Returns:
            ``(title, content, keywords_text)`` from the coordinator snapshot,
            or ``None`` when no Database Note session is active.
        """
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            return None
        return snapshot.title, snapshot.body, snapshot.keywords_text
    @on(Button.Pressed, "#library-note-edit")
    def handle_library_note_edit_mode(self, event: Button.Pressed) -> None:
        """Show the retained editable Database Note surface."""
        event.stop()
        if self._library_notes_view != "editor":
            return
        self._library_note_preview = False
        self._library_note_context = False
        self._apply_library_note_presentation_state()
    @on(Button.Pressed, "#library-note-preview")
    def handle_library_note_preview_toggle(self, event: Button.Pressed) -> None:
        """Show the retained read-only Markdown preview.

        The coordinator already owns every raw field, so recomposition can
        switch presentation without taking a second mutable draft snapshot.

        Args:
            event: Button press event emitted by the editor's Preview/Edit
                action.
        """
        event.stop()
        if (
            self._library_notes_view != "editor"
            or self._library_note_autosave_state == "conflict"
        ):
            return
        if self._library_note_session.snapshot is None:
            return
        self._library_note_context = False
        self._library_note_preview = True
        self._apply_library_note_presentation_state()
        # task-32249: the footer promises "pgup/pgdn scroll" the moment
        # Preview lands, but the region is the scroll owner and focus was
        # still on the Preview button -- the keys did nothing until the
        # reader clicked inside the box. Info already focuses its region on
        # arrival; Preview now does the same.
        try:
            preview = self.query_one("#library-note-preview-region")
        except (NoMatches, QueryError):
            return
        preview.focus()
    @on(Button.Pressed, "#library-note-context")
    def handle_library_note_context_open(self, event: Button.Pressed) -> None:
        """Show the stable Context region without replacing editor widgets.

        Args:
            event: Button press emitted by the editor's Context action.

        Returns:
            None.
        """
        event.stop()
        snapshot = self._library_note_session.snapshot
        if (
            self._library_notes_view != "editor"
            or snapshot is None
            or snapshot.in_conflict
            or self._library_note_confirming_delete
        ):
            return
        self._library_note_context = True
        self._apply_library_note_presentation_state()
        try:
            context = self.query_one("#library-note-context-region")
        except (NoMatches, QueryError):
            return
        context.focus()
    @on(Button.Pressed, "#library-note-context-back")
    def handle_library_note_context_back(self, event: Button.Pressed) -> None:
        """Return to the Edit or Preview presentation that opened Context.

        Args:
            event: Button press emitted by the Context region's Back action.

        Returns:
            None.
        """
        event.stop()
        if not self._library_note_context:
            return
        self._library_note_context = False
        self._apply_library_note_presentation_state()
        try:
            self.query_one("#library-note-context", Button).focus()
        except (NoMatches, QueryError):
            return
    async def _export_library_note(self, export_format: str) -> None:
        """Push the Export dialog for the open Library note.

        Mirrors the retired standalone Notes screen's export dialog flow --
        a ``FileSave`` prompt pre-filled with a sanitized default filename,
        whose callback writes the built export content once a path is
        chosen. The export reads the *live* editor widgets (via
        ``_read_library_note_editor_fields``), never the DB, so unlike
        Save there is nothing to flush first.

        Note: the real ``Third_Party.textual_fspicker.FileSave`` dialog
        only accepts ``location``/``title``/``default_file`` (not the
        ``default_filename``/``context`` kwargs the retired screen passed
        it, which would have raised ``TypeError`` if that path ever
        actually ran) -- this uses the dialog's real constructor shape.

        Args:
            export_format: ``"markdown"`` for the frontmatter export
                (Export .md), or ``"text"`` for the plain-text export
                (Export .txt).
        """
        if self._library_notes_view != "editor" or not self._selected_note_id:
            return
        fields = self._read_library_note_editor_fields()
        if fields is None:
            return
        operation = self._begin_library_notes_operation("export")
        if operation is None:
            return
        title, content, keywords_text = fields
        note_id = self._selected_note_id
        safe_title = (
            "".join(
                char
                for char in (title.strip() or "note")
                if char.isalnum() or char in (" ", "-", "_")
            ).rstrip()
            or "note"
        )
        default_filename = f"{safe_title}.{'md' if export_format == 'markdown' else 'txt'}"
        dialog_title = (
            "Export Note as Markdown"
            if export_format == "markdown"
            else "Export Note as Text"
        )
        from .library_file_export import library_export_picker_location  # lazy, TASK-34000.3

        await self.app.push_screen(
            FileSave(
                location=library_export_picker_location(self.app),
                title=dialog_title,
                default_file=default_filename,
            ),
            callback=lambda path: self.call_after_refresh(
                self._write_library_note_export_file,
                path,
                export_format,
                title,
                content,
                keywords_text,
                note_id,
                operation,
            ),
        )
    @on(Button.Pressed, "#library-note-context-export-md")
    @on(Button.Pressed, "#library-note-export-md")
    async def handle_library_note_export_markdown(self, event: Button.Pressed) -> None:
        """Export the open note as Markdown via a ``FileSave`` dialog.

        Args:
            event: Button press event emitted by the editor's "Export .md" action.
        """
        event.stop()
        await self._export_library_note("markdown")
    @on(Button.Pressed, "#library-note-context-export-txt")
    @on(Button.Pressed, "#library-note-export-txt")
    async def handle_library_note_export_text(self, event: Button.Pressed) -> None:
        """Export the open note as plain text via a ``FileSave`` dialog.

        Args:
            event: Button press event emitted by the editor's "Export .txt" action.
        """
        event.stop()
        await self._export_library_note("text")
    @on(Button.Pressed, "#library-note-context-copy")
    @on(Button.Pressed, "#library-note-copy")
    def handle_library_note_copy(self, event: Button.Pressed) -> None:
        """Copy the open Library note to the clipboard as markdown.

        Uses the app's ``copy_to_clipboard`` seam (the same
        ``getattr``-gated pattern every other Library handoff/action in
        this screen already uses) rather than importing ``pyperclip``
        directly the way the retired standalone Notes screen's copy action
        did -- that makes this testable via a recorded fake the way the
        rest of this screen's actions are, and doesn't add a hard runtime
        dependency on a package that isn't always installed/working.

        Args:
            event: Button press event emitted by the editor's Copy action.
        """
        event.stop()
        notify = getattr(self.app_instance, "notify", None)
        if self._library_notes_view != "editor" or not self._selected_note_id:
            return
        fields = self._read_library_note_editor_fields()
        if fields is None:
            return
        operation = self._begin_library_notes_operation("copy")
        if operation is None:
            return
        title, content, keywords_text = fields
        note_id = self._selected_note_id
        export_content = build_note_export_content(
            title, content, keywords_text, note_id, "markdown"
        )
        copy_to_clipboard = getattr(self.app_instance, "copy_to_clipboard", None)
        if not callable(copy_to_clipboard):
            if callable(notify):
                notify(
                    "Clipboard copy is unavailable in this runtime.", severity="warning"
                )
            self._finish_library_notes_operation(
                operation,
                success=False,
                failure_next_action="enable clipboard access and try again",
            )
            return
        try:
            copy_to_clipboard(export_content)
        except Exception as exc:
            logger.opt(exception=True).warning(
                f"Failed to copy Library note {note_id!r} to clipboard."
            )
            if callable(notify):
                notify(f"Error copying note: {type(exc).__name__}", severity="error")
            self._finish_library_notes_operation(
                operation,
                success=False,
                failure_next_action="check clipboard access and try again",
            )
            return
        if callable(notify):
            notify("Note copied to clipboard as markdown!", severity="information")
        self._finish_library_notes_operation(operation, success=True)
    def _selected_library_note_handoff_payload(self) -> ChatHandoffPayload | None:
        """Build the Console handoff payload for the open Library note.

        Mirrors ``_selected_media_handoff_payload``: reads the currently
        open note's live (possibly unsaved) editor fields rather than a
        list-row selection, matching the local-note handoff shape the
        retired standalone Notes screen staged.

        Returns:
            A ``ChatHandoffPayload`` staging the open note as Console
            context, or ``None`` when no note is currently open.
        """
        if self._library_notes_view != "editor" or not self._selected_note_id:
            return None
        fields = self._read_library_note_editor_fields()
        if fields is None:
            return None
        title, content, keywords_text = fields
        note_id = self._selected_note_id
        keywords = self._library_note_keywords_from_input(keywords_text) or []
        return ChatHandoffPayload.from_source_content(
            source="notes",
            item_type="note",
            title=title.strip() or "Untitled Note",
            body=content,
            source_id=str(note_id),
            suggested_prompt="Use this note as context and help me work with it.",
            runtime_backend="local",
            source_owner="local",
            source_selector_state="local",
            discovery_owner="notes",
            discovery_entity_id=str(note_id),
            scope_type="global",
            metadata={
                "note_version": self._library_note_version,
                "keywords": keywords,
            },
        )
    def _link_open_note_to_active_workspace(self) -> tuple[str, str, str]:
        """Link the open note into the active workspace (task-32536 AC#1).

        The remedy the refusal used to name without offering -- the
        conversation reader's "Use as source" precedent (task-32107), minus
        the receipt: the hand-off's own status line reports the link.

        Returns:
            ``(workspace_name, written_workspace_id, written_note_id)``.
            ``workspace_name`` is the active workspace the note belongs to
            once this returns, or ``""`` when nothing could be linked (no
            registry, no active workspace, no open note, or the write
            failed) -- the hand-off stages nothing on ``""``. The two
            ``written_*`` ids are set only when THIS call inserted the
            membership, and together they name the exact row to roll back
            when the hand-off then fails; they also let the caller say what
            actually happened -- the gate is profile-wide (any unlinked
            source row closes it), so an already-linked note takes this
            branch too and used to be announced as a fresh link.
        """
        registry = getattr(self.app_instance, "workspace_registry_service", None)
        note_id = str(self._selected_note_id or "").strip()
        if registry is None or not note_id:
            return "", "", ""
        written_workspace_id = ""
        written_note_id = ""
        try:
            active = registry.get_active_workspace()
            if active is None:
                return "", "", ""
            # ``link_membership`` is INSERT OR IGNORE; read first so a stale
            # cached gate never writes a membership that is already there.
            already_linked = any(
                membership.workspace_id == active.workspace_id
                for membership in registry.get_item_memberships(
                    item_type="note", item_id=note_id
                )
            )
            if not already_linked:
                snapshot = self._library_note_session.snapshot
                title = (snapshot.title if snapshot is not None else "").strip()
                registry.link_membership(
                    active.workspace_id,
                    item_type="note",
                    item_id=note_id,
                    title=title or "Untitled Note",
                )
                written_workspace_id = active.workspace_id
                written_note_id = note_id
        except Exception as error:
            logger.warning(
                "Library note could not be linked to the active workspace",
                error_type=type(error).__name__,
            )
            return "", "", ""
        self._invalidate_library_workspace_depth_state()
        return (
            self._library_workspace_depth_state().workspace_name,
            written_workspace_id,
            written_note_id,
        )

    def _unlink_note_from_workspace(self, workspace_id: str, note_id: str) -> bool:
        """Undo the membership this hand-off just wrote.

        No surface in the app removes an ``item_type="note"`` membership --
        Notes has no unlink affordance and the only other unlink call site
        (``Research_Workspace/local_adapter.remove_source``) is hardcoded to
        media -- so a hand-off that fails after linking has to undo its own
        write rather than strand one the user can neither see nor remove.

        Both ids are the ones the insert used, passed in rather than re-read
        from ``self._selected_note_id``: the inverse must not depend on a
        seam it does not control leaving the selection alone, or a future
        hand-off that changes the open note would unlink a different one.

        Args:
            workspace_id: Workspace this hand-off linked the note into.
            note_id: Note whose membership this hand-off inserted.

        Returns:
            Whether the membership is gone.
        """
        registry = getattr(self.app_instance, "workspace_registry_service", None)
        note_id = str(note_id or "").strip()
        if registry is None or not note_id:
            return False
        try:
            # Wider than the insert on purpose: `unlink_membership` with the
            # default `role="source"` also prunes this item from the
            # workspace's RAG scope, which `link_membership` never wrote. The
            # scope is meant to be a subset of the memberships (the shipped
            # writer seeds it from them), so an entry naming a note that is no
            # longer a member would dangle; for a link this hand-off just made
            # the prune is a no-op, and the row it drops when the scope empties
            # under `empty_is_scoped=False` reads exactly like the empty
            # unscoped scope it would otherwise leave behind.
            registry.unlink_membership(workspace_id, item_type="note", item_id=note_id)
        except Exception as error:
            logger.warning(
                "Library note workspace link could not be rolled back",
                error_type=type(error).__name__,
            )
            return False
        self._invalidate_library_workspace_depth_state()
        return True

    def _open_selected_library_note_handoff(self) -> tuple[str, str]:
        """Stage the note open in the editor into Console via the shared handoff.

        Mirrors ``_open_selected_media_handoff`` for the payload and the app
        seam. task-32536 AC#1: the blocker on a fresh profile is the
        workspace gate (PROVEN: every new note is ``not_in_active_workspace``),
        not Console readiness -- so a note the gate refuses is linked to the
        active workspace first, and only a failed link refuses.

        Returns:
            ``(blocker, completion)``. ``blocker`` is ``""`` on success, else
            one complete sentence naming what stopped the hand-off and its
            remedy -- the operation's only message (AC#2), never a toast.
            ``completion`` is the success line's clause, naming what actually
            happened to the workspace link: linked, already linked, or staged
            without linking.
        """
        payload = self._selected_library_note_handoff_payload()
        if payload is None:
            return "No note is open. Next: open a note, then try again.", ""
        open_chat_with_handoff = getattr(
            self.app_instance, "open_chat_with_handoff", None
        )
        # Read BEFORE the link below: nothing in the app removes a note
        # membership, so a hand-off that cannot succeed must not write one.
        if not callable(open_chat_with_handoff):
            return (
                "Can't use this note in Console — Console handoff is "
                "unavailable. Next: restart Chatbook, then try again."
            ), ""
        completion = "Staged in Console"
        workspace = ""
        written_workspace_id = ""
        written_note_id = ""
        if not self._library_workspace_depth_state().context_handoff_enabled:
            workspace, written_workspace_id, written_note_id = (
                self._link_open_note_to_active_workspace()
            )
            if not workspace:
                registry = getattr(
                    self.app_instance, "workspace_registry_service", None
                )
                if registry is None:
                    return (
                        "Can't use this note in Console — the workspace "
                        "registry is unavailable. Next: restart Chatbook, "
                        "then try again."
                    ), ""
                return (
                    "Can't use this note in Console — the note could not be "
                    "linked to the active workspace. Next: try again."
                ), ""
            completion = (
                f"Linked to {workspace} · staged in Console"
                if written_workspace_id
                else f"Already linked to {workspace} · staged in Console"
            )
        try:
            open_chat_with_handoff(payload, action_label="Use in Console")
        except Exception as error:
            logger.warning(
                "Library note Console handoff failed",
                error_type=type(error).__name__,
            )
            if written_workspace_id and not self._unlink_note_from_workspace(
                written_workspace_id, written_note_id
            ):
                return (
                    "Can't use this note in Console — Console could not take "
                    f"it, and the note stayed linked to {workspace}. "
                    "Next: try again."
                ), ""
            return (
                "Can't use this note in Console — Console could not take it. "
                "Next: try again."
            ), ""
        return "", completion
    @on(Button.Pressed, "#library-note-context-use-in-console")
    @on(Button.Pressed, "#library-note-use-in-console")
    def handle_library_note_use_in_console(self, event: Button.Pressed) -> None:
        """Hand the open note off to Console as chat context.

        Args:
            event: Button press event emitted by the editor's
                "Use in Console" action.
        """
        event.stop()
        operation = self._begin_library_notes_operation("console")
        if operation is None:
            return
        blocker, completion = self._open_selected_library_note_handoff()
        self._finish_library_notes_operation(
            operation,
            success=not blocker,
            completion_next_action=completion,
            failure_line=blocker,
        )
    @on(Button.Pressed, "#library-notes-source-files")
    async def _show_library_file_notes(self, event: Button.Pressed) -> None:
        """Leave Database Notes safely and lazily mount File Notes."""
        event.stop()
        if self._prompts_state.mutation_in_flight:
            return
        if self._library_notes_source == LIBRARY_NOTES_SOURCE_FILES:
            return
        await self._flush_library_note_save()
        if self._library_note_dirty:
            return
        items_focus = self._capture_library_notes_focus_identity(source_items=True)
        self._notes_state.source_return_items_focus = (
            items_focus if self._library_notes_view == "editor" else None
        )
        if self._library_notes_view == "list":
            self._library_notes_browse_return_receipt = (
                self._capture_library_notes_browse_return_receipt(focus=items_focus)
            )
        # Leaving the list dismisses its Delete Undo receipt (task-32142).
        self._library_note_delete_receipt = None
        self._evacuate_library_notes_authority_focus("database")
        self._supersede_library_notes_navigation(render=False)
        _sync_library_canvas(
            self, "notes", allow_screen_fallback=False, sync_notes_work=False
        )
        if self._library_file_notes_workspace is None:
            self._library_file_notes_workspace = (
                self._library_file_notes_workspace_factory()
            )
        workspace = self._library_file_notes_workspace
        self._acknowledge_library_destination_change()
        self._set_library_notes_source(LIBRARY_NOTES_SOURCE_FILES)
        # task-2850: the Files-mode Escape binding only fires while
        # ``_file_notes_active()`` is true, so the footer's advertised keys
        # must follow this same transition or Escape works unadvertised.
        self._register_footer_shortcuts()
        try:
            database_shell = self.query_one(
                ".library-notes-route", LibraryAdaptiveReaderShell
            )
            shell_grid = self.query_one("#library-shell-grid", Horizontal)
        except (NoMatches, QueryError):
            self.refresh(recompose=True)
            self.call_after_refresh(
                self._restore_library_notes_authority_focus,
                "files",
            )
        else:
            if workspace._reader_shell is None:
                shell_state = build_library_shell_state(
                    self._build_library_shell_input(),
                    selected_row_id=self._library_selected_row_id,
                )
                workspace.configure_reader_shell(
                    library_pane=LibraryRail(
                        shell_state,
                        self._library_rail_preferences(),
                        query=self._library_rail_search_value(),
                        search_placeholder=self._library_rail_search_placeholder(),
                        workspaces_body_factory=self._compose_workspaces_rail_body,
                        top_action_factory=self._compose_library_rail_top_action,
                        lifecycle=self._library_lifecycle,
                        onboarding_all_empty=self._library_onboarding_all_empty,
                        id="library-file-notes-rail",
                        classes="destination-workbench-pane",
                    ),
                    layout=self._library_file_notes_reader_layout,
                )
            if not workspace.is_attached:
                await shell_grid.mount(workspace, before=database_shell)
            database_shell.display = False
            database_shell.library.display = False
            workspace.display = True
            self._sync_library_notes_source_controls()
            self.call_after_refresh(
                self._sync_library_file_notes_reader_layout_from_shell
            )
            self.call_after_refresh(self._hide_library_adaptive_reader_rail_collapse)
            # TASK-41601: only once that layout sync has opened or closed the
            # Files pane can its search box be told from Change…, as on the
            # compose path.
            self.call_after_refresh(
                self._restore_library_notes_authority_focus, "files"
            )
        # The production app can recompose Library after the initial mount-time
        # responsive callback. Measure again once the Files canvas owns its
        # final shell geometry so a compact terminal cannot retain stale wide
        # presentation state from startup.
        self.call_after_refresh(self._update_library_notes_responsive_state)
    def _sync_library_notes_source_controls(self) -> None:
        """Patch the retained Notes source strip after an in-place switch."""
        database_selected = self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
        # task-32136: mirrors the compose-time rule -- wide Folder files is
        # a mode of Notes, so its two switches stay on the strip.
        wide_focused_task = (
            not database_selected
            and not self._file_notes_active()
            and not self._library_notes_compact
            and self._library_notes_focused_task_active()
        )
        try:
            database = self.query_one("#library-notes-source-database", Button)
            files = self.query_one("#library-notes-source-files", Button)
            separator = self.query_one("#library-notes-source-separator", Widget)
            task_return = self.query_one("#library-notes-task-return", Button)
        except (NoMatches, QueryError):
            return
        database.set_class(database_selected, "-selected")
        files.set_class(not database_selected, "-selected")
        for control in (database, files, separator):
            control.display = not wide_focused_task
        task_return.display = wide_focused_task
    @on(Button.Pressed, "#library-notes-task-return")
    async def _return_from_library_notes_task(self, event: Button.Pressed) -> None:
        """Return through the active Notes owner's existing guarded exit."""
        event.stop()
        if self._file_notes_active():
            await self._return_to_library_database_notes()
            return
        if (
            self._library_notes_workflow_active()
            and self._library_notes_view == "editor"
        ):
            await self._exit_library_note_editor_guarded()
    @on(Button.Pressed, "#library-notes-source-database")
    async def _show_library_database_notes(self, event: Button.Pressed) -> None:
        """Return to Database Notes only after the File Notes leave guard."""
        event.stop()
        if self._prompts_state.mutation_in_flight:
            return
        await self._return_to_library_database_notes()
    @on(FileNotesReloadConfirmationChanged)
    def _handle_file_notes_reload_confirmation_changed(
        self,
        event: FileNotesReloadConfirmationChanged,
    ) -> None:
        """Keep footer and F1 help truthful for the inline decision state."""
        event.stop()
        if event.control is self._library_file_notes_workspace:
            self._register_footer_shortcuts()
    @on(FileNotesEditableOpened)
    def _handle_file_notes_editable_opened(
        self,
        event: FileNotesEditableOpened,
    ) -> None:
        """Activate work-first only for the current admitted Folder identity."""
        event.stop()
        if (
            event.control is self._library_file_notes_workspace
            and self._library_notes_source == LIBRARY_NOTES_SOURCE_FILES
        ):
            self._dispatch_library_notes_work_session(
                NotesWorkSessionEvent.EDITABLE_ITEM_OPENED
            )
    @on(FileNotesIdentityCleared)
    def _handle_file_notes_identity_cleared(
        self,
        event: FileNotesIdentityCleared,
    ) -> None:
        """Reset Folder work-first only at an explicit identity clear."""
        event.stop()
        if event.control is self._library_file_notes_workspace:
            self._dispatch_library_notes_work_session(
                NotesWorkSessionEvent.FOLDER_IDENTITY_CLEARED
            )
    @on(FileNotesRootChanged)
    def _handle_file_notes_root_changed(
        self,
        event: FileNotesRootChanged,
    ) -> None:
        """Reset Folder work-first after the current root binding changes."""
        event.stop()
        if event.control is self._library_file_notes_workspace:
            self._dispatch_library_notes_work_session(
                NotesWorkSessionEvent.FOLDER_ROOT_CHANGED
            )

    def _try_switch_retained_library_notes_route(self, row_id: str) -> bool:
        """Handle Notes list/Create navigation within the retained reader.

        Args:
            row_id: Library destination after the leave guards admitted it.

        Returns:
            True for an in-place transition or an already visible list.
        """
        entering_create = (
            row_id == LIBRARY_ROW_CREATE_NOTE
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
            and self._library_notes_view == "list"
        )
        leaving_create = (
            row_id == LIBRARY_ROW_BROWSE_NOTES
            and self._library_selected_row_id == LIBRARY_ROW_CREATE_NOTE
        )
        reentering_browse = (
            row_id == self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
        )
        if not (
            (entering_create or leaving_create or reentering_browse)
            and self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
            and self.is_mounted
        ):
            return False
        try:
            reader = self.query_one(".library-notes-route", LibraryAdaptiveReaderShell)
            rail = self.query_one("#library-rail", LibraryRail)
            header = self.query_one("#library-header-line", Static)
        except (NoMatches, QueryError):
            return False
        if (
            reentering_browse
            and self._library_notes_view == "list"
            and reader.effective_layout.items_open
        ):
            self._library_notes_stage = "notes"
            return True

        self._acknowledge_library_destination_change()
        self._library_navigation_context_generation += 1
        self._pending_library_source_open = None
        self._library_notes_operation = None
        self._supersede_library_notes_navigation()
        if not self._library_note_create_running:
            self._library_note_create_status = ""
        self._dispatch_database_note_identity_cleared()
        self._reset_library_note_editor_state()
        self._set_library_destination_with_conversation_fence(row_id)
        if reentering_browse:
            self._library_notes_filter = ""
            self._library_notes_filter_records = None
            self._library_notes_filter_generation += 1
            self._library_notes_tree_filter_state = None
            self._library_notes_browse_return_receipt = None
            self._request_library_notes_tree_initial_load()
        self._library_notes_explicit_stage_intent = True
        self._library_notes_stage = "notes"
        self._invalidate_library_workspace_depth_state()
        self._register_footer_shortcuts()

        shell = build_library_shell_state(
            self._build_library_shell_input(),
            selected_row_id=self._library_selected_row_id,
        )
        self._library_selected_row_id = shell.selected_row_id
        rail.apply_selection(
            shell,
            lifecycle=self._library_lifecycle,
            onboarding_all_empty=self._library_onboarding_all_empty,
        )
        header.update(self._library_header_line(shell.header_line))
        if leaving_create:
            _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
            return True
        identity = LibraryNotesFocusIdentity(
            stage="notes",
            region="create" if entering_create else "navigator",
            note_id=None,
            semantic_role="create-template:blank" if entering_create else "filter",
        )
        _sync_library_canvas(
            self,
            "notes",
            then=lambda: self._restore_library_notes_focus_identity(identity),
        )
        return True
    @on(Button.Pressed, "#library-notes-sort")
    def handle_library_notes_sort(self, event: Button.Pressed) -> None:
        """Toggle the direct Library notes sort chooser.

        Args:
            event: Button press event emitted by the notes sort control.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        self._library_notes_sort_choices_visible = (
            not self._library_notes_sort_choices_visible
        )

        # TASK-34000.28 (N-30): the strip opened but focus stayed in the
        # filter, under a footer reading "enter choose sort" -- Enter would
        # have submitted the filter. Same hand-off as the Skills twin
        # (``handle_library_skills_sort``): land on the active ``✓`` choice
        # when the strip opens, and back on the opener when it closes.
        def focus_open_strip() -> None:
            self._focus_library_choice_strip_active(
                ".library-notes-sort-choice",
                self._library_notes_sort,
            )

        def focus_opener() -> None:
            self._focus_library_note_control("#library-notes-sort")

        _sync_library_canvas(
            self,
            "notes",
            then=(
                focus_open_strip
                if self._library_notes_sort_choices_visible
                else focus_opener
            ),
        )
    @on(Button.Pressed, ".library-notes-sort-choice")
    def handle_library_notes_sort_choice(self, event: Button.Pressed) -> None:
        """Apply the exact sort value carried by one direct choice."""
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        # task-14902: the shared strip composer stashes the payload as
        # ``choice_value`` (the sync panel's convention).
        requested = str(getattr(event.button, "choice_value", "") or "")
        if requested not in {"newest", "oldest", "title"}:
            return
        changed = requested != self._library_notes_sort
        self._library_notes_sort = requested
        self._library_notes_sort_choices_visible = False
        self._library_notes_select_mode = False
        self._library_notes_row_selection.clear()
        if changed:
            # task-32172: the sort value IS the tree's repository ORDER BY,
            # so a new one has to be re-paged. Re-sorting the loaded window
            # in place could not move a note across a page boundary, and the
            # next page load would contradict it.
            self._request_library_notes_tree_initial_load()

        # TASK-34000.28 (N-30): choosing closes the strip, so focus goes back
        # to the Sort control the chooser was opened from (the Escape path in
        # ``action_library_notes_escape`` already does this).
        def focus_opener() -> None:
            self._focus_library_note_control("#library-notes-sort")

        _sync_library_canvas(self, "notes", then=focus_opener)
    @on(Button.Pressed, "#library-notes-new")
    async def handle_library_notes_new(self, event: Button.Pressed) -> None:
        """Open the in-Library Create surface from Navigator."""
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        await self._select_library_rail_row(LIBRARY_ROW_CREATE_NOTE)
    def _land_on_library_notes_page(self) -> None:
        """Land where the blank Notes page puts focus, never in the filter.

        TASK-41128 (owner, 2026-11-15: "Library notes page/blank center"):
        the exits from Create, Add from files, Import once and Manage sync
        folders land on the first note row through the list entry channel.
        Once the list has loaded with no note row ("No notes yet." or a
        filter with no match) the page's New button takes it, not the filter.
        """
        self._arm_library_list_entry_focus(empty_target="#library-notes-new")
    def _focus_library_notes_filter_input(self) -> None:
        """Restore focus to the notes filter box after a filter recompose."""
        try:
            self.query_one("#library-notes-filter", Input).focus()
        except (NoMatches, QueryError):
            pass
    def _focus_library_notes_lasting_control(self) -> None:
        """Focus the safe primary control after a lasting-sync recompose."""
        try:
            self.query_one(LibraryNotesAddFromFilesCanvas).focus_first_safe_control()
        except (NoMatches, QueryError):
            pass

    def _focus_library_notes_sync_roots_control(self) -> None:
        """Focus the primary control after a Manage sync folders recompose."""
        try:
            self.query_one(LibraryNotesSyncRootsCanvas).focus_first_safe_control()
        except (NoMatches, QueryError):
            pass
    def _focus_library_note_import_control(self) -> None:
        """Land a re-entry to the running import on its progress region.

        TASK-34000.40 fix round 1 (review R0 M-7): this focused the enabled
        primary action -- Cancel import while importing -- so a blind Enter
        after View import cancelled a half-imported folder. The stepper's own
        focusable scroll owner (role ``import-body``) has no Enter action;
        Cancel import stays painted and one Tab away.
        """
        try:
            self.query_one("#note-import-body").focus()
        except (NoMatches, QueryError):
            pass
    async def _reconcile_library_notes_list_canvas(self) -> None:
        """Publish a completed editor-to-list transition before returning."""
        self._request_library_notes_tree_initial_load()
        _sync_library_canvas(
            self,
            "notes",
            then=self._focus_library_notes_filter_input,
        )
    def _publish_library_note_import_snapshot(
        self, snapshot: LibraryNoteImportSnapshot
    ) -> None:
        """Retain completion while patching the DOM only on its visible route."""
        owned_before = self._import_review_owns_the_pane()
        previous = self._library_note_import_snapshot
        self._library_note_import_snapshot = snapshot
        if (
            _library_screen_is_current(self._screen)
            and self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
        ):
            if self._library_notes_view == "list":
                if (
                    previous.phase != snapshot.phase
                    or previous.reopen_label != snapshot.reopen_label
                ):
                    _sync_library_canvas(self, "notes")
                return
            if self._library_notes_view != "import":
                return
            canvases = self.query(LibraryNoteImportCanvas)
            if canvases and canvases.first().snapshot == snapshot:
                return
            # Entering or leaving the review changes who owns the pane
            # (task-32250 AC#6), and only this seam sees that transition.
            if self._import_review_owns_the_pane() != owned_before:
                self._sync_library_notes_reader_layout_from_shell()
            _sync_library_canvas(self, "notes")
            # The import tier's Esc chip reads this phase: re-derive it here, as
            # the lasting-sync publish does, not only when focus happens to move.
            self._apply_library_notes_footer_context()
    def _refresh_after_library_note_import(self) -> None:
        """Refresh local list/count and folder tree after execution settles.

        Final review I-2: an import ending is a release like any other --
        the one release body runs after the reload (which settles any owed
        tree reload itself), so a Trash page read queued under a Restore
        runs once and the Trash's busy reason ("Restore waits…" or "Delete
        forever waits…") clears without the user pressing anything.
        """
        refresh_count = getattr(
            self._screen, "_refresh_notes_rail_count_immediately", None
        )
        if callable(refresh_count):
            refresh_count()
        self._refresh_local_source_snapshot()
        self._request_library_notes_tree_initial_load()
        # A writer that was already in flight when the import began owns its
        # own release (its ``finally``); the import must not clear its flag.
        if not LibraryNotesController._library_notes_writer_held(self):
            LibraryNotesController._release_library_notes_mutation(self)
    def _publish_library_notes_lasting_sync_snapshot(
        self, snapshot: LibraryNotesLastingSyncSnapshot
    ) -> None:
        """Retain one typed projection and patch only a visible inert route."""

        self._library_notes_lasting_sync_snapshot = snapshot
        if self.is_mounted:
            self._apply_library_notes_footer_context()
            # TASK-34000.2: a Check, Recovery or conflict choice can hold or
            # release a folder; the tree, list and editor follow it.
            notes_sync_attention.schedule_library_notes_sync_attention(self)
        if (
            self.is_mounted
            and self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
            and self._library_notes_view in {"lasting_add", "lasting_roots"}
        ):
            _sync_library_canvas(self, "notes")
    def _notify_library_note_import_failure(self) -> None:
        """Show one bounded recovery notification without leaking backend detail."""
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(
                "Notes import needs attention. Review the import panel and try again.",
                severity="warning",
            )
    async def _settle_library_notes_sync_start(self) -> None:
        """Give a lazily scheduled notes-sync start a bounded chance to settle.

        TASK-34000.71: the app's ``ensure_notes_sync_runtime_started`` is
        idempotent (it returns boot's own task, or the one the screen's
        constructor scheduled); a task still pending is awaited for at most
        ``_NOTES_SYNC_START_SETTLE_SECONDS`` through a shield, so a timeout
        never cancels the start itself. A failed start is the done-callback's
        to log; here it only means the chooser reads the honest status.

        Fix round 1. M-1: only the task the LAZY path scheduled is waited
        on (``_notes_sync_runtime_lazy_start_task``) -- boot's own start is
        repainted by its done-callback, so holding the screen pump for the
        bound would buy nothing. M-4: the start being cancelled is read as
        its status (return); this handler being cancelled is re-raised.
        """
        app_instance = self.app_instance
        ensure_started = getattr(
            app_instance, "ensure_notes_sync_runtime_started", None
        )
        task = ensure_started() if callable(ensure_started) else None
        if task is None or task.done():
            return
        if task is not getattr(
            app_instance, "_notes_sync_runtime_lazy_start_task", None
        ):
            return
        try:
            await asyncio.wait_for(
                asyncio.shield(task), timeout=_NOTES_SYNC_START_SETTLE_SECONDS
            )
        except asyncio.CancelledError:
            if task.cancelled():
                return
            raise
        except Exception:  # noqa: BLE001 - the timeout, or the start's own failure
            return
    @on(Button.Pressed, "#library-notes-add-from-files")
    async def handle_library_notes_add_from_files(self, event: Button.Pressed) -> None:
        """Open the one authority chooser before any source picker."""
        event.stop()
        owner = self._library_note_import_controller
        reopen = bool(owner.reopen_label)
        if self._library_notes_writer_held() or (self._library_notes_mutation_fenced() and not reopen):
            return
        note_flush = await self._flush_library_note_save()
        if note_flush.kind is not NoteFlushOutcomeKind.PERMITTED:
            return
        if reopen or owner.reopen_label:
            if not owner.reopen_label and owner.snapshot.can_revisit_receipt:
                owner.revisit_receipt()
            self._library_notes_view = "import"
            self._apply_library_notes_footer_context()
            _sync_library_canvas(
                self, "notes", then=self._focus_library_note_import_control
            )
            return
        self._supersede_library_notes_navigation()
        # task-32142 AC#4: see the matching comment in
        # ``_show_library_file_notes`` -- Add from files is the other
        # workflow the critique caught a stale delete receipt surviving.
        self._library_note_delete_receipt = None
        # TASK-34000.17: one entry means "start Add from files". The return is
        # ignored on purpose -- while a check or activation is running the
        # canvas paints that step's own progress (AC#2); once it settles and
        # the user leaves, the next open resets to the chooser. Fix round 1
        # (I-1): a setup review still held on arrival (a route that skipped
        # ‹ Notes) is released FIRST -- the reset would otherwise drop the
        # review's root id and orphan the runtime's provisional lease. The
        # exits (‹ Notes, Esc, the rail, the receipt's Manage sync folders)
        # release too; a repeat here is a runtime no-op for a root already
        # released, so this is the belt behind those braces.
        if self._library_notes_sync_controller.snapshot.phase not in {
            "checking",
            "activating",
        }:
            await self._library_notes_sync_controller.abandon_setup()
        # TASK-34000.71 AC#4: the chooser re-reads availability from the
        # runtime (``begin_add_from_files``), so let a lazily scheduled start
        # settle first -- bounded, because this is the cheap no-root probe.
        await self._settle_library_notes_sync_start()
        if owner.reopen_label:
            self._library_notes_view = "import"
            _sync_library_canvas(self, "notes", then=self._focus_library_note_import_control)
            return
        self._library_notes_sync_controller.begin_add_from_files()
        self._library_notes_lasting_origin = "setup"
        self._library_notes_view = "lasting_add"
        self._apply_library_notes_footer_context()
        _sync_library_canvas(
            self, "notes", then=self._focus_library_notes_lasting_control
        )
    @on(LibraryNotesAddFromFilesCanvas.RelationshipRequested)
    def handle_library_notes_relationship_choice(
        self, event: LibraryNotesAddFromFilesCanvas.RelationshipRequested
    ) -> None:
        """Keep the inert chooser honest and reuse the incumbent import flow."""

        event.stop()
        if self._library_notes_view != "lasting_add" or self._library_note_import_controller.selection_locked:
            return
        route = self._library_notes_sync_controller.choose_relationship(
            event.relationship
        )
        if route == "import":
            self._library_notes_lasting_origin = None
            self._library_notes_view = "import"
            self._apply_library_notes_footer_context()
            _sync_library_canvas(self, "notes")
            self._push_library_note_import_picker()
            return
        _sync_library_canvas(
            self,
            "notes",
            then=(
                self._focus_library_notes_lasting_control
                if route == "configure"
                else None
            ),
        )
    @on(LibraryNotesAddFromFilesCanvas.SetupChanged)
    def handle_library_notes_lasting_setup_changed(
        self, event: LibraryNotesAddFromFilesCanvas.SetupChanged
    ) -> None:
        event.stop()
        self._library_notes_sync_controller.set_setup(event.field, event.value)
    @on(LibraryNotesAddFromFilesCanvas.FolderRequested)
    def handle_library_notes_lasting_folder_requested(
        self, event: LibraryNotesAddFromFilesCanvas.FolderRequested
    ) -> None:
        """Open the folder-only picker for "Keep a folder synced".

        ``SelectDirectory``, not ``FileOpen(offer_select_folder=True)``
        (task-32611 AC#1/#2). This door can only answer with a folder -- the
        callback below has always dropped anything else on the floor -- yet it
        pushed the files-AND-folder dialog, whose field is labelled "File
        name", whose placeholder reads "File name or path" and whose listing
        shows every file in the folder as if one were pickable. Critique #4
        met all three under the title "Choose a folder to keep synced". The
        folder-only mode of the same picker family says "Folder path:",
        pre-fills it, lists folders only and offers just the two buttons that
        can act on one.
        """
        event.stop()

        async def selected(path: Path | None) -> None:
            if path is None or not path.is_dir():
                return
            self._persist_library_notes_sync_location(path)
            controller = self._library_notes_sync_controller
            controller.set_setup("folder", str(path))
            if not controller.snapshot.setup.display_name:
                controller.set_setup("display_name", path.name)

        self.app.push_screen(
            SelectDirectory(
                title="Choose a folder to keep synced",
                location=self._library_notes_sync_browse_location(),
                notes_context=picker_recent_context("library.notes_sync"),
            ),
            selected,
        )

    def _library_notes_sync_browse_location(self) -> str:
        """Return where "Keep a folder synced" should open (task-32174 AC#2).

        Keyed independently (``library.notes_sync``) from Import once and
        the ingest browser -- each picker context remembers its own
        last-used directory. The stored value is persisted user state, so it
        is validated in ``library_browse_location`` before it is used.
        """
        # task-32251 AC#5: falls through to `[notes] sync_directory`, then
        # home (`browse_start_directory`).
        return str(
            browse_start_directory(
                get_cli_setting("library.notes_sync", "last_directory", None)
            )
        )

    def _persist_library_notes_sync_location(self, selected_path: Path) -> None:
        """Off the event loop: remember the picked sync-folder directory."""
        generation = claim_browse_directory("library.notes_sync", "last_directory")
        self.run_worker(
            lambda: remember_browse_directory(
                "library.notes_sync",
                "last_directory",
                selected_path,
                generation,
                recent_context=picker_recent_context("library.notes_sync"),
            ),
            thread=True,
        )
    @on(LibraryNotesAddFromFilesCanvas.CheckRequested)
    async def handle_library_notes_lasting_check(
        self, event: LibraryNotesAddFromFilesCanvas.CheckRequested
    ) -> None:
        event.stop()
        if event.source is None:
            await self._library_notes_sync_controller.check_setup()
            return
        await self._library_notes_sync_controller.recheck_review(
            event.root_id, event.observation_token, event.source
        )
    @on(LibraryNotesAddFromFilesCanvas.ApplyRequested)
    async def handle_library_notes_lasting_apply(
        self, event: LibraryNotesAddFromFilesCanvas.ApplyRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.apply_reviewed(
            event.root_id, event.observation_token
        )
        if self._library_notes_sync_controller.snapshot.phase == "roots":
            self._library_notes_lasting_origin = None
            self._library_notes_view = "lasting_roots"
            self._apply_library_notes_footer_context()
            _sync_library_canvas(
                self, "notes", then=self._focus_library_notes_sync_roots_control
            )
    @on(LibraryNotesAddFromFilesCanvas.ActivateRequested)
    async def handle_library_notes_lasting_activate(
        self, event: LibraryNotesAddFromFilesCanvas.ActivateRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.activate_root(
            event.root_id, event.observation_token
        )
        if self._library_notes_sync_controller.snapshot.phase == "roots":
            self._library_notes_view = "lasting_roots"
            _sync_library_canvas(
                self, "notes", then=self._focus_library_notes_sync_roots_control
            )
    @on(LibraryNotesAddFromFilesCanvas.ChoiceRequested)
    def handle_library_notes_lasting_choice(
        self, event: LibraryNotesAddFromFilesCanvas.ChoiceRequested
    ) -> None:
        event.stop()
        self._library_notes_sync_controller.stage_attention_choice(
            event.root_id,
            event.observation_token,
            event.binding_id,
            event.choice,
        )
    @on(LibraryNotesAddFromFilesCanvas.ViewRequested)
    def handle_library_notes_lasting_comparison(
        self, event: LibraryNotesAddFromFilesCanvas.ViewRequested
    ) -> None:
        """Run the private comparison away from the Textual message pump."""

        event.stop()
        self.run_worker(
            self._library_notes_sync_controller.show_conflict_comparison(
                event.root_id,
                event.observation_token,
                event.binding_id,
            ),
            exclusive=True,
            group="library_notes_sync_comparison",
        )
    @on(LibraryNotesAddFromFilesCanvas.ReturnRequested)
    def handle_library_notes_lasting_comparison_return(
        self, event: LibraryNotesAddFromFilesCanvas.ReturnRequested
    ) -> None:
        event.stop()
        self._library_notes_sync_controller.return_to_conflict_choices(
            event.root_id,
            event.observation_token,
            event.binding_id,
        )
    @on(LibraryNotesAddFromFilesCanvas.UndoRequested)
    async def handle_library_notes_lasting_undo(
        self, event: LibraryNotesAddFromFilesCanvas.UndoRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.undo_conflict_resolution(
            event.root_id,
            event.observation_token,
            event.operation_id,
            history_page=event.page,
        )
        if self._library_notes_sync_controller.snapshot.phase == "roots":
            self._library_notes_lasting_origin = None
            self._library_notes_view = "lasting_roots"
            self._apply_library_notes_footer_context()
            _sync_library_canvas(
                self, "notes", then=self._focus_library_notes_sync_roots_control
            )
    @on(LibraryNotesAddFromFilesCanvas.DismissRequested)
    async def handle_library_notes_lasting_dismiss(
        self, event: LibraryNotesAddFromFilesCanvas.DismissRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.dismiss_conflict_receipt(
            event.root_id, event.observation_token, event.operation_id
        )
    @on(LibraryNotesAddFromFilesCanvas.HistoryRequested)
    async def handle_library_notes_lasting_history(
        self, event: LibraryNotesAddFromFilesCanvas.HistoryRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.open_resolution_history(
            event.root_id, event.observation_token
        )
    @on(LibraryNotesAddFromFilesCanvas.HistoryPageRequested)
    async def handle_library_notes_lasting_history_page(
        self, event: LibraryNotesAddFromFilesCanvas.HistoryPageRequested
    ) -> None:
        event.stop()
        await self._library_notes_sync_controller.page_resolution_history(
            event.root_id,
            event.observation_token,
            event.from_page,
            event.page,
        )
    @on(LibraryNotesAddFromFilesCanvas.HistoryReturnRequested)
    def handle_library_notes_lasting_history_return(
        self, event: LibraryNotesAddFromFilesCanvas.HistoryReturnRequested
    ) -> None:
        event.stop()
        self._library_notes_sync_controller.return_from_resolution_history(
            event.root_id, event.observation_token, event.from_page
        )
    @on(LibraryNotesAddFromFilesCanvas.PageRequested)
    def handle_library_notes_lasting_review_page(
        self, event: LibraryNotesAddFromFilesCanvas.PageRequested
    ) -> None:
        event.stop()
        self._library_notes_sync_controller.page_review(
            event.root_id,
            event.observation_token,
            event.from_page,
            event.page,
        )
    @on(LibraryNotesSyncRootsCanvas.PageRequested)
    def handle_library_notes_lasting_root_page(
        self, event: LibraryNotesSyncRootsCanvas.PageRequested
    ) -> None:
        event.stop()
        page = self._library_notes_sync_controller.snapshot.root_page + event.delta
        self._library_notes_sync_controller.set_root_page(page)
    @on(LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested)
    def handle_library_notes_sync_receipts_retry(
        self, event: LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested
    ) -> None:
        """Re-read every sync folder's write history (TASK-34000.30 N-19)."""
        event.stop()
        notes_sync_attention.schedule_manage_sync_folders_receipts(self)
    @on(LibraryNotesSyncRootsCanvas.RootActionRequested)
    async def handle_library_notes_lasting_root_action(
        self, event: LibraryNotesSyncRootsCanvas.RootActionRequested
    ) -> None:
        event.stop()
        controller = self._library_notes_sync_controller
        if event.action == "check":
            await controller.sync_now(event.root_id)
            # task-32604 AC#3: the check builds a complete review and used to
            # leave the user on the roots list looking at it through a
            # closed door. A check that found effects lands on them; one
            # that found none says so and stays put. The row keeps the
            # Review the runtime's own ``review_changes`` now offers, so a
            # later visit reaches the same review without re-checking.
            if (
                self.is_mounted
                and self._library_notes_view == "lasting_roots"
                and controller.snapshot.phase == "review"
            ):
                self._library_notes_lasting_origin = "roots"
                self._library_notes_view = "lasting_add"
                self._apply_library_notes_footer_context()
                _sync_library_canvas(
                    self, "notes", then=self._focus_library_notes_lasting_control
                )
        elif event.action in {"migration", "review"}:
            self._library_notes_lasting_origin = "roots"
            self._library_notes_view = "lasting_add"
            self._apply_library_notes_footer_context()
            _sync_library_canvas(
                self, "notes", then=self._focus_library_notes_lasting_control
            )
            if event.action == "migration":
                await controller.check_migration(event.root_id)
            else:
                await controller.check_root(event.root_id)
        elif event.action == "pause":
            await controller.pause_root(event.root_id)
        elif event.action == "resume":
            await controller.resume_root(event.root_id)
        elif event.action == "recover":
            root = next(
                (
                    row
                    for row in controller.snapshot.roots
                    if row.root_id == event.root_id
                ),
                None,
            )
            if root is not None and root.action_id is not None:
                await controller.resolve_cleanup(event.root_id, root.action_id)
            else:
                controller.stage_root_action(event.root_id, "recover")
        elif event.action == "disconnect":
            await controller.disconnect_root(
                event.root_id, keep_folder_organization=True
            )
        else:
            controller.stage_root_action(event.root_id, "retarget")
    @on(LibraryNotesAddFromFilesCanvas.BackRequested)
    @on(LibraryNotesSyncRootsCanvas.BackRequested)
    async def handle_library_notes_lasting_back(self, event: Any) -> None:
        """Return from a directly mounted inert surface without mutation."""

        event.stop()
        if isinstance(
            event, LibraryNotesAddFromFilesCanvas.BackRequested
        ) and LibraryNotesController._library_notes_lasting_back_returns_to_roots(self):
            LibraryNotesController._return_to_library_notes_sync_roots(self)
            return
        await self._exit_library_notes_lasting_sync()
    def _library_notes_lasting_back_returns_to_roots(self) -> bool:
        """The one decision: does this lasting-sync canvas go back to Sync folders?

        TASK-34000.40 fix round 1 (review R0 I-1). True for the add-from-files
        canvas of a review opened from Manage sync folders. The back control's
        words (``_library_notes_lasting_snapshot_for_canvas``), the back
        control, Escape and the footer's Escape chip all read this.
        """
        return (
            self._library_notes_view == "lasting_add"
            and self._library_notes_lasting_origin == "roots"
        )
    def _return_to_library_notes_sync_roots(self) -> None:
        """Leave a review opened from Manage sync folders for the folder list.

        Focus lands on the list's own back control, so the next key has
        somewhere to go whichever way the user left (button or Escape).
        """
        self._library_notes_sync_controller.return_to_roots()
        self._library_notes_lasting_origin = None
        self._library_notes_view = "lasting_roots"
        self._apply_library_notes_footer_context()
        _sync_library_canvas(
            self,
            "notes",
            then=lambda: self._focus_library_note_control("#notes-sync-roots-back"),
        )
        # TASK-34000.30 fix round 1: the list reads Receipts on every arrival
        # (``return_to_roots`` marked them unread) -- here after a review,
        # which may just have written files and notes.
        notes_sync_attention.schedule_manage_sync_folders_receipts(self)
    def _library_notes_lasting_snapshot_for_canvas(
        self,
    ) -> LibraryNotesLastingSyncSnapshot | None:
        """The lasting-sync snapshot, its back control named for the route in.

        TASK-34000.40 N-34 (AC#6): a review opened from Manage sync folders
        goes back there (``handle_library_notes_lasting_back``), yet its back
        control read "‹ Notes" on every route.
        """
        snapshot = self._library_notes_lasting_sync_snapshot
        if snapshot is None or not (
            LibraryNotesController._library_notes_lasting_back_returns_to_roots(self)
        ):
            return snapshot
        return dataclasses.replace(snapshot, back_label=LASTING_SYNC_BACK_TO_ROOTS_LABEL)
    async def _exit_library_notes_lasting_sync(self) -> bool:
        """Settle provisional authority before leaving a lasting-sync canvas."""

        phase = self._library_notes_sync_controller.snapshot.phase
        if phase in {"checking", "activating"}:
            self._apply_library_notes_footer_context()
            return False
        await self._library_notes_sync_controller.abandon_setup()
        self._supersede_library_notes_navigation()
        self._library_notes_lasting_origin = None
        self._library_notes_view = "list"
        if not self._library_notes_filter:
            for notes_canvas in self.query("#library-notes-canvas"):
                clear_draft = getattr(notes_canvas, "clear_filter_draft", None)
                if callable(clear_draft):
                    clear_draft()
        _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
        return True
    @on(Button.Pressed, "#library-notes-import-back")
    def handle_library_notes_import_back(self, event: Button.Pressed) -> None:
        """Return to Notes while any running import continues off-canvas."""
        event.stop()
        self._library_notes_view = "list"
        _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
    @on(LibraryNoteImportCanvas.AddSourceRequested)
    def handle_library_note_import_add_source(
        self, event: LibraryNoteImportCanvas.AddSourceRequested
    ) -> None:
        """Open the picker to add one more file to a file selection.

        Args:
            event: The canvas request raised by *Add another file*.
        """
        event.stop()
        self._push_library_note_import_picker()
    @on(LibraryNoteImportCanvas.ChangeSourceRequested)
    def handle_library_note_import_change_source(
        self, event: LibraryNoteImportCanvas.ChangeSourceRequested
    ) -> None:
        """Reopen the picker; the selection changes only if one comes back.

        Args:
            event: The canvas request raised by *Change selection*.
        """
        event.stop()
        self._push_library_note_import_picker(replace=True)
    @on(LibraryNoteImportCanvas.ClearSourceRequested)
    def handle_library_note_import_clear_source(
        self, event: LibraryNoteImportCanvas.ClearSourceRequested
    ) -> None:
        """Drop the chosen source without leaving the import workflow.

        Args:
            event: The canvas request raised by *Clear*.
        """
        event.stop()
        if self._library_note_import_controller.selection_locked:
            return
        self._library_note_import_controller.clear_selection()
    @on(LibraryNoteImportCanvas.GroupActionRequested)
    def handle_library_note_import_group_action(
        self, event: LibraryNoteImportCanvas.GroupActionRequested
    ) -> None:
        """Apply one group's bulk action, reporting a rejected payload.

        Args:
            event: The canvas request carrying the group's classification and
                the action to apply. Values that name no enum member are
                refused by the controller and surface as a failure notice.
        """
        event.stop()
        try:
            self._library_note_import_controller.set_group_action(
                event.classification, event.action
            )
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
    @on(LibraryNoteImportCanvas.DestinationChanged)
    def handle_library_note_import_destination(
        self, event: LibraryNoteImportCanvas.DestinationChanged
    ) -> None:
        event.stop()
        try:
            self._library_note_import_controller.set_destination(event.destination)
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
    async def _run_library_note_import_check(self) -> None:
        try:
            await self._library_note_import_controller.check()
        except Exception as exc:  # noqa: BLE001 - controller publishes safe recovery
            logger.warning(
                "Notes import check failed; error_type={}", type(exc).__name__
            )
            self._notify_library_note_import_failure()
    @on(LibraryNoteImportCanvas.CheckRequested)
    def handle_library_note_import_check(
        self, event: LibraryNoteImportCanvas.CheckRequested
    ) -> None:
        event.stop()
        self.run_worker(
            self._run_library_note_import_check(),
            exclusive=True,
            group="library_note_import_check",
        )
    @on(LibraryNoteImportCanvas.ObsidianModeToggled)
    def handle_library_note_import_obsidian_mode(
        self, event: LibraryNoteImportCanvas.ObsidianModeToggled
    ) -> None:
        """Re-run the read-only check with the requested vault-reading mode.

        Args:
            event: The canvas toggle carrying the requested `enabled` mode.
        """
        event.stop()
        try:
            self._library_note_import_controller.set_obsidian_mode(event.enabled)
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
            return
        self.run_worker(
            self._run_library_note_import_check(),
            exclusive=True,
            group="library_note_import_check",
        )
    @on(LibraryNoteImportCanvas.CollisionNameChanged)
    def handle_library_note_import_collision_name(
        self, event: LibraryNoteImportCanvas.CollisionNameChanged
    ) -> None:
        event.stop()
        if self._library_note_import_controller.selection_locked:
            return
        self._library_note_import_controller.set_collision_name(event.name)
    @on(LibraryNoteImportCanvas.CollisionChoiceRequested)
    def handle_library_note_import_collision_choice(
        self, event: LibraryNoteImportCanvas.CollisionChoiceRequested
    ) -> None:
        event.stop()
        try:
            self._library_note_import_controller.set_collision_choice(event.choice)
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
    @on(LibraryNoteImportCanvas.UncertainMatchConfirmed)
    def handle_library_note_import_confirm_match(
        self, event: LibraryNoteImportCanvas.UncertainMatchConfirmed
    ) -> None:
        event.stop()
        try:
            self._library_note_import_controller.confirm_uncertain(event.item_id)
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
    @on(LibraryNoteImportCanvas.ItemActionRequested)
    def handle_library_note_import_item_action(
        self, event: LibraryNoteImportCanvas.ItemActionRequested
    ) -> None:
        event.stop()
        try:
            self._library_note_import_controller.set_item_action(
                event.item_id, event.action
            )
        except (TypeError, ValueError):
            self._notify_library_note_import_failure()
    @on(LibraryNoteImportCanvas.PageRequested)
    def handle_library_note_import_page(
        self, event: LibraryNoteImportCanvas.PageRequested
    ) -> None:
        event.stop()
        if self._library_note_import_controller.selection_locked:
            return
        current = self._library_note_import_controller.snapshot.page.page_number
        self._library_note_import_controller.set_page(current + event.delta)
    @on(LibraryNoteImportCanvas.ViewImportedNotesRequested)
    def handle_library_note_import_view_notes(
        self, event: LibraryNoteImportCanvas.ViewImportedNotesRequested
    ) -> None:
        """Leave the settled receipt for the list the import just filled.

        task-32622 AC#1. The destination is the same list "‹ Notes" reaches
        (``handle_library_notes_import_back``) -- the import controller
        already reloads Notes when execution settles
        (``_refresh_after_settlement``), so the rows are fresh by the time
        this runs.

        Focus lands where Import once's Escape does (TASK-41504, TASK-41128).

        TASK-34000.30 (N-27): an ordinary completion can reveal the first
        created note unless the user's own input comes first. Filed-only,
        partial, and recovery receipts leave the ordinary landing in place.
        """
        event.stop()
        snapshot = self._library_note_import_controller.snapshot
        if (
            not _library_screen_is_current(self._screen)
            or self._library_selected_row_id != LIBRARY_ROW_BROWSE_NOTES
            or self._library_notes_source != LIBRARY_NOTES_SOURCE_DATABASE
            or self._library_notes_view != "import"
            or snapshot.phase is not NoteImportPhase.RECEIPT
            or event.revision != snapshot.revision
        ):
            return
        self._library_notes_view = "list"
        self._import_reveal_note_id = ""
        note_id = snapshot.receipt_reveal_note_id
        if not note_id:
            _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
            return

        def arrive() -> None:
            # After the list has recomposed: the landing arms first, so it
            # owns focus through the reveal's own repaints.
            self._land_on_library_notes_page()
            self._import_reveal_note_id = note_id
            self.run_worker(
                self._reveal_imported_note(note_id),
                exclusive=True,
                group="library_notes_locator",
            )

        _sync_library_canvas(self, "notes", then=arrive)

    async def _reveal_imported_note(self, note_id: str) -> None:
        """Reveal one imported note and move the arrival's focus onto it.

        TASK-34000.30 (N-27). The locator only reveals and selects
        (``focus=False``). One that takes focus is superseded by any focus
        event, and the reveal's own repaints make several -- Textual's reset
        onto a pane grip, the filter's re-focus -- so it gave up mid-walk
        (measured: a destination two folders deep stayed shut, focus left
        in the filter). Focus moves to the note only while the arrival's
        hand-off (``_import_reveal_note_id``) stands, which only real input
        withdraws: a slow reveal still lands, however long its walk took
        (review I-1). A note the locator cannot find leaves the first-row
        landing in place (TASK-41504).

        The landing is the locator's own focus tail (review M-1): the
        presence-guarded tree sync, fenced on the owners the locator checked
        -- and on the hand-off, read when the recompose runs, which is also
        when the first-row landing is disarmed. Disarmed earlier, it left a
        refresh in which nothing withheld that sync's restore from input.

        Args:
            note_id: The receipt's first imported note.
        """
        located = await self._locate_library_notes_tree_target(
            note_id=note_id, focus=False
        )
        if not (located and self.is_mounted and self._import_reveal_note_id == note_id):
            if self._import_reveal_note_id == note_id:
                self._import_reveal_note_id = ""
            return
        state = self._notes_state
        owners = (
            state.navigation_generation,
            state.tree_topology_epoch,
            state.tree_lifecycle_generation,
        )
        identity = LibraryNotesFocusIdentity(
            stage="notes",
            region="navigator",
            note_id=note_id,
            semantic_role=f"note-placement:{state.tree_selected_placement_id}",
        )

        def current() -> bool:
            state = self._notes_state
            return self._import_reveal_note_id == note_id and owners == (
                state.navigation_generation,
                state.tree_topology_epoch,
                state.tree_lifecycle_generation,
            )

        def land() -> bool:
            if not current():
                return False
            self._import_reveal_note_id = ""
            # Otherwise it re-takes the first row on every repaint left in
            # its window.
            if getattr(self._screen, "_library_pending_list_entry_focus", False):
                self._screen._disarm_library_list_entry_focus()
            return self._restore_library_notes_focus_identity(identity)

        self._screen._sync_library_notes_tree_canvas_if_present(
            then=land, notes_focus_identity=identity, deferred_guard=current
        )
    @on(LibraryNoteImportCanvas.RetryRequested)
    def handle_library_note_import_retry(
        self, event: LibraryNoteImportCanvas.RetryRequested
    ) -> None:
        event.stop()
        if (
            not _library_screen_is_current(self._screen)
            or self._library_notes_view != "import"
            or self._library_notes_mutation_fenced()
        ):
            return
        try:
            self._library_note_import_controller.admit_execution(
                retry=True, expected_revision=event.revision
            )
        except Exception as exc:  # noqa: BLE001 - publish only bounded recovery
            logger.warning(
                "Notes import retry admission failed; error_type={}",
                type(exc).__name__,
            )
            self._notify_library_note_import_failure()
            return
    @on(LibraryNoteImportCanvas.CancelRequested)
    def handle_library_note_import_cancel(
        self, event: LibraryNoteImportCanvas.CancelRequested
    ) -> None:
        event.stop()
        owner = self._library_note_import_controller
        if (
            _library_screen_is_current(self._screen)
            and self._library_notes_view == "import"
            and event.revision == owner.snapshot.revision
        ):
            owner.cancel()
    @on(Button.Pressed, "#library-notes-export")
    async def handle_library_notes_export(self, event: Button.Pressed) -> None:
        """Open the export canvas scoped to Notes.

        Args:
            event: Button press event emitted by the notes list canvas's
                "Export…" action.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        await self._open_library_export_canvas(ExportScope(kind="notes"))
    @on(Button.Pressed, ".library-notes-folder-row")
    def handle_library_notes_folder_row(self, event: Button.Pressed) -> None:
        """Select one real folder and expand or collapse it (Enter or a click)."""
        event.stop()
        folder_id = str(getattr(event.button, "folder_id", "") or "")
        if not folder_id:
            return
        self._library_notes_tree_selected_placement_id = str(
            getattr(event.button, "placement_id", "") or ""
        )
        self._toggle_library_notes_folder(folder_id)

    def _toggle_library_notes_folder(self, folder_id: str) -> None:
        """Expand or collapse one folder -- expansion state only.

        TASK-34000.28 fix round 1 (I-3): split out of the press handler so
        Right/Left can toggle without SELECTING. Selection retargets the
        folder toolbar's Rename / Move / Remove; a navigation key must not.

        Args:
            folder_id: The folder's stable identity (never the Unfiled group).
        """
        if folder_id in self._library_notes_tree_expanded_ids:
            self._library_notes_tree_expanded_ids.remove(folder_id)
            _sync_library_canvas(self, "notes")
            return
        self._library_notes_tree_expanded_ids.add(folder_id)
        _sync_library_canvas(
            self,
            "notes",
            then=partial(self._ensure_library_notes_folder_slices, folder_id),
        )

    def _ensure_library_notes_folder_slices(self, folder_id: str) -> None:
        """Request the folders AND placements slices of one expanded folder, once each.

        TASK-34000.28 N-28: the locator expanded a destination by loading only
        its ``folders`` slice; its notes stayed ``uninitialized`` until the user
        collapsed and re-expanded it. The toggle path already loaded both -- this
        is that loop, shared by the toggle and the tree locator. It only
        REQUESTS reads (worker slices); a slice that is already loaded,
        loading, or stale is left to its own refresh.

        Args:
            folder_id: The expanded folder's stable identity. A folder that is
                no longer expanded (collapsed before the deferred call ran)
                requests nothing.
        """
        if folder_id not in self._library_notes_tree_expanded_ids:
            return
        for kind in ("folders", "placements"):
            key = NotesBranchKey(folder_id, kind)
            state = self._library_notes_tree_branches.get(key)
            if state is None or state.freshness == "uninitialized":
                self._request_library_notes_tree_slice(key)

    def _library_notes_folder_row_arrow(self, row: Button, key: str) -> bool:
        """Right expands a focused folder row; Left collapses it or climbs to its parent.

        TASK-34000.28 (N-22). The screen's ``on_key`` asks this for a focused
        ``library-notes-folder-row`` outside select mode.

        Toggling goes through ``_toggle_library_notes_folder``, the same
        expand/collapse step Enter and a click use, but NOT the row's press:
        fix round 1 (I-3) -- the press also SELECTS the folder, which
        retargeted the folder toolbar's Rename / Move / Remove from the
        keyboard walk alone. Only ``tree_expanded_ids`` changes here (a view
        fact, memory-only); never the selection, a note or a folder. Left on
        an already-collapsed row moves focus to the parent folder row (the
        nearest earlier sibling with a smaller ``tree_depth``) and toggles
        nothing; a collapsed root has nowhere to climb and the key is simply
        claimed.

        Args:
            row: The focused folder row.
            key: ``"right"`` or ``"left"``.

        Returns:
            ``True`` when the key was the tree's to claim (a real folder row,
            even when nothing changed). ``False`` for a row with no folder
            identity -- the automatic Unfiled group -- so the caller leaves
            the key untouched.
        """
        folder_id = str(getattr(row, "folder_id", "") or "")
        if not folder_id:
            return False
        expanded = folder_id in self._library_notes_tree_expanded_ids
        if key == "right":
            if not expanded:
                self._toggle_library_notes_folder(folder_id)
            return True
        if expanded:
            self._toggle_library_notes_folder(folder_id)
            return True
        parent = _previous_folder_row_above(row)
        if parent is not None:
            # Same reveal as the Up/Down walker: scroll only as far as the
            # row needs, never centre the list on it (TASK-34000.7).
            parent.focus(scroll_visible=False)
            parent.scroll_visible(animate=False, immediate=True)
        return True
    @on(Button.Pressed, "#library-notes-select-toggle")
    async def handle_library_notes_select_toggle(self, event: Button.Pressed) -> None:
        """Enter/exit notes select mode; clears the selection set (both on enter and exit).

        Flushes any dirty edit first (awaited) so entering select mode
        never strands a dirty note edit mid-save -- select mode is only
        reachable from the notes list view, but the flush stays
        unconditional here to mirror ``handle_library_notes_row``'s
        always-flush-first behavior.

        TASK-15457 renames the unrelated sync-panel constructor field and
        routes this structural list change through the Notes canvas's own
        ``sync_state`` hook.

        Args:
            event: Button press event emitted by the notes canvas's
                Select/Done toggle.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        note_flush = await self._flush_library_note_save()
        if note_flush.kind is not NoteFlushOutcomeKind.PERMITTED:
            return
        self._library_notes_select_mode = not self._library_notes_select_mode
        self._library_notes_row_selection.clear()
        self._notes_state.select_actions_visible = False  # TASK-34000.29 (N-14)
        _sync_library_canvas(self, "notes")
    @on(Button.Pressed, "#library-notes-select-clear")
    def handle_library_notes_select_clear(self, event: Button.Pressed) -> None:
        """Clear the current notes selection without leaving select mode.

        Rebuilds only the mounted Notes canvas.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        self._library_notes_row_selection.clear()
        # TASK-34000.29 (N-14): nothing is checked, so no bulk action is open.
        self._notes_state.select_actions_visible = False
        _sync_library_canvas(self, "notes")
    def action_library_notes_toggle_row_selection(self) -> None:
        """Keyboard Space: toggle the focused Notes row (TASK-34000.29 N-14).

        The Notes twin of ``action_library_media_toggle_row_selection``, and
        the same as pressing the row in select mode: memory only, nothing is
        written. The binding is priority, and ``check_action`` claims only a
        focused Notes row in select mode (ruling T7-c), so every other
        control -- the pane grips included -- keeps its own Space.

        Ruling T7-b: a priority binding never reaches ``on_key``, so the
        user's own key withdraws a pending programmatic focus landing (Back's
        row re-focus, the filter's Down hand-off) here, as every other
        real-input site does.
        """
        self._screen._withdraw_library_notes_pending_focus_handoffs()
        state = self._notes_state
        if not state.select_mode or self._library_notes_mutation_fenced():
            return
        focused = self.focused
        if focused is None or not focused.has_class("library-notes-row"):
            return
        note_id = str(getattr(focused, "note_id", "") or "")
        if not note_id:
            return
        state.tree_selected_placement_id = str(getattr(focused, "placement_id", "") or "")
        state.row_selection.toggle(note_id)
        _apply_library_row_toggle(self._screen, "notes", focused, note_id)
    @on(Button.Pressed, "#library-notes-select-actions")
    def handle_library_notes_select_actions(self, event: Button.Pressed) -> None:
        """Open or close the select strip's Actions… chooser (TASK-34000.29 N-14).

        Owner question 4: Move to folder… / Add keyword… / Remove keyword…
        in one strip under the select row, the Sort chooser's shape. Opening
        lands focus on the first choice; closing returns it to Actions….
        Nothing is written here.
        """
        event.stop()
        state = self._notes_state
        if (
            self._library_notes_mutation_fenced()
            or not state.select_mode
            or not state.row_selection.count
        ):
            return
        state.select_actions_visible = not state.select_actions_visible

        def focus_open_strip() -> None:
            self._focus_library_choice_strip_active(
                ".library-notes-select-action-choice", ""
            )

        def focus_opener() -> None:
            self._focus_library_note_control("#library-notes-select-actions")

        _sync_library_canvas(
            self,
            "notes",
            then=focus_open_strip if state.select_actions_visible else focus_opener,
        )
    @on(Button.Pressed, ".library-notes-select-action-choice")
    def handle_library_notes_select_action_choice(self, event: Button.Pressed) -> None:
        """Open the picker or dialog one Actions… choice needs (TASK-34000.29 N-14).

        A choice only ASKS: the bulk seams run from the picker's or dialog's
        own Enter/Choose/Apply with a value, never from Escape, Cancel or the
        backdrop (those return ``None``). The chooser closes first and focus
        goes back to Actions…, so that is the opener the dialog returns focus
        to when it is dismissed.
        """
        event.stop()
        state = self._notes_state
        choice = str(getattr(event.button, "choice_value", "") or "")
        note_ids = tuple(sorted(state.row_selection.ids))
        state.select_actions_visible = False
        runnable = bool(
            note_ids
            and state.select_mode
            and not self._library_notes_mutation_fenced()
            and choice in {"move", "add_keyword", "remove_keyword"}
        )

        def focus_opener_then_ask() -> None:
            # Synchronously (``Widget.focus`` is deferred): the dialog records
            # the focused widget as the opener it returns focus to, and the
            # choice that was focused is gone with the strip. Measured live:
            # a deferred focus left the dialog returning focus to the filter.
            for opener in self.query("#library-notes-select-actions").results(
                Button
            ):
                self._library_notes_programmatic_focus_target = opener
                self.set_focus(opener, scroll_visible=False)
            if not runnable:
                return
            if choice == "move":
                self._choose_library_notes_bulk_move_target(note_ids)
            else:
                self._ask_library_notes_bulk_keyword(
                    note_ids, remove=choice == "remove_keyword"
                )

        _sync_library_canvas(self, "notes", then=focus_opener_then_ask)
    def _choose_library_notes_bulk_move_target(self, note_ids: tuple[str, ...]) -> None:
        """Push the all-folders picker for a bulk move (TASK-34000.29 N-14)."""
        # Imported here (ADR-097): dev's ab43a0303b made the folder dialog a
        # lazy import, so this keeps it out of the boot import graph.
        from ...Widgets.Library.library_note_folder_dialog import (
            LibraryNoteFolderTargetDialog,
        )

        # The receipt names the folder the user picked, as the picker
        # painted it -- remembered from the pages the picker was served.
        paths: dict[str, str] = {}

        async def loader(query: str, offset: int) -> NoteFolderChildPage:
            page = await self._page_library_notes_folder_targets(query, offset)
            paths.update(
                (folder.folder_id, folder.path.strip("/").replace("/", " / "))
                for folder in page.folders
            )
            return page

        count = len(note_ids)
        self.app.push_screen(
            LibraryNoteFolderTargetDialog(
                title=f"Move {count} {_notes_noun(count)} to…", loader=loader
            ),
            lambda target_id: (
                self._bulk_move_library_notes(
                    note_ids, target_id, destination_label=paths.get(target_id, "")
                )
                if target_id
                else None
            ),
        )
    def _ask_library_notes_bulk_keyword(
        self, note_ids: tuple[str, ...], *, remove: bool
    ) -> None:
        """Push the one-keyword dialog for a bulk keyword change (N-14)."""
        # Imported here (ADR-097), beside the folder dialogs it shares a
        # module with.
        from ...Widgets.Library.library_note_folder_dialog import (
            LibraryNoteKeywordDialog,
        )

        count = len(note_ids)
        noun = _notes_noun(count)
        self.app.push_screen(
            LibraryNoteKeywordDialog(
                title=(
                    f"Remove a keyword from {count} {noun}"
                    if remove
                    else f"Add a keyword to {count} {noun}"
                ),
            ),
            lambda keyword: (
                self._bulk_keyword_library_notes(note_ids, keyword, remove=remove)
                if keyword
                else None
            ),
        )
    def _claim_library_notes_bulk(self) -> bool:
        """Take the Notes single-writer interlock for one bulk action.

        The same claim ``_schedule_library_notes_tree_mutation`` makes:
        synchronous, so a second bulk action, Create or a folder action
        cannot start until the worker releases it, and the tree's paging is
        fenced so a page in flight cannot land over the change.
        """
        if self._library_notes_mutation_fenced():
            return False
        self._library_notes_mutation_in_flight = True
        self._screen._fence_library_notes_tree_mutation()
        return True
    def _bulk_move_library_notes(
        self,
        note_ids: tuple[str, ...],
        destination_id: str,
        *,
        destination_label: str = "",
    ) -> bool:
        """Move every note in ``note_ids`` into one folder (TASK-34000.29 N-14).

        Each note takes the single-note ``move_placement`` shape: placed in
        the destination first, then detached from every MANUAL folder it was
        in, so a failure part-way leaves it in both folders rather than in
        none. Sync-managed placements are never touched.

        Args:
            note_ids: The checked notes.
            destination_id: The folder the picker returned.
            destination_label: That folder's path as the picker painted it.

        Returns:
            Whether the worker was started.
        """
        if not note_ids or not destination_id or not self._claim_library_notes_bulk():
            return False
        self.run_worker(
            self._run_library_notes_bulk_move(
                note_ids, destination_id, destination_label or "the folder"
            ),
            exclusive=True,
            group="library_notes_bulk",
        )
        _sync_library_canvas(self, "notes")
        return True
    async def _run_library_notes_bulk_move(
        self, note_ids: tuple[str, ...], destination_id: str, destination_label: str
    ) -> None:
        app = self.app_instance
        try:
            service = app.notes_scope_service
        except AttributeError:
            service = None
        common = {"scope": "local_note", "user_id": self._library_notes_user_id()}
        moved: list[str] = []
        try:
            for note_id in note_ids:
                try:
                    if await self._move_one_library_note(
                        service, common, note_id, destination_id
                    ):
                        moved.append(note_id)
                except Exception as exc:  # noqa: BLE001 - counted, never raised
                    logger.warning(
                        "Bulk note move left one note where it was; error_type={}",
                        type(exc).__name__,
                    )
        finally:
            # Final review I-3: the one release, so what it owes runs here
            # too. The bulk's own in-place refresh (``_finish_library_notes_
            # bulk`` below) IS the reload a held-back visit owed (ruling
            # T7-f), rows kept, so the release must not start a fresh visit
            # over the selection first.
            self._tree_reload_owed = False
            LibraryNotesController._release_library_notes_mutation(self)
        total = len(note_ids)
        receipt = (
            f"Moved {len(moved)} of {total} {_notes_noun(total)} to {destination_label}"
        )
        failed = tuple(note_id for note_id in note_ids if note_id not in moved)
        snapshot = self._library_note_session.snapshot
        if snapshot is not None and snapshot.note_id in moved:
            # Info's "Location" names the folders; the open note just moved.
            self._start_library_note_fact_loads(snapshot.note_id)
        await self._finish_library_notes_bulk(
            receipt, failed, failed_verb="did not move"
        )
    @staticmethod
    async def _move_one_library_note(
        service: Any, common: dict[str, str], note_id: str, destination_id: str
    ) -> bool:
        """Place one note in ``destination_id``, then lift its other manual placements."""
        placements = await service.list_note_placements_for_sync(
            **common, note_id=note_id
        )
        sources = [
            placement
            for placement in placements
            if placement.ownership == "manual"
            and not placement.owner_id
            and placement.folder_id != destination_id
        ]
        if not await service.attach_note_to_folder(
            **common, folder_id=destination_id, note_id=note_id
        ):
            return False
        for placement in sources:
            if not await service.detach_note_from_folder(
                **common,
                folder_id=placement.folder_id,
                note_id=note_id,
                expected_version=placement.version,
            ):
                return False
        return True
    def _bulk_keyword_library_notes(
        self, note_ids: tuple[str, ...], keyword: str, *, remove: bool
    ) -> bool:
        """Add or remove one keyword on every note in ``note_ids`` (N-14).

        The keyword is parsed the way the editor's keywords field parses
        one, so a comma cannot smuggle in a second keyword. The open note's
        editor holds its keywords in its draft, and every save writes that
        list whole -- so a busy open note is left alone (named in the
        receipt), and a changed one is reloaded from the database.

        Returns:
            Whether the worker was started.
        """
        parsed = self._library_note_keywords_from_input(keyword) or []
        if len(parsed) != 1:
            app = self.app_instance
            try:
                notify = app.notify
            except AttributeError:
                notify = None
            if callable(notify):
                # A toast: select mode hides the status line a notice uses,
                # and the dialog has closed (review R0 M-8: a lone comma
                # used to close it with no word at all).
                notify(
                    "Enter one keyword at a time — a comma separates keywords."
                    if parsed
                    else "No keywords entered — nothing changed.",
                    severity="warning",
                    markup=False,
                )
            return False
        if not note_ids or not self._claim_library_notes_bulk():
            return False
        self.run_worker(
            self._run_library_notes_bulk_keyword(note_ids, parsed[0], remove),
            exclusive=True,
            group="library_notes_bulk",
        )
        _sync_library_canvas(self, "notes")
        return True
    async def _run_library_notes_bulk_keyword(
        self, note_ids: tuple[str, ...], keyword: str, remove: bool
    ) -> None:
        """Change one keyword on every checked note (N-14), then the receipt.

        PR #3423 review I-2: each note goes through
        ``NotesScopeService.change_local_note_keyword`` -- the editor's own
        keyword path -- not plain database link writes, so the scope
        service's policy gate applies and a ready Sync v2 profile records
        the organization intents another device syncs from. A note the gate
        (or a sync group that is not ready) refuses is counted as not
        changed: the receipt names it, and why, and it stays checked.

        PR #3423 re-review N-1/N-2: each note commits on its own, so the
        ChaChaNotes write lock is held for one note at a time and a note
        whose change raises rolls back whole. TASK-34000.116: the Sync v2
        profile is resolved, and its group's readiness checked, once before
        the first note's transaction, so no note reads the profile store
        while it holds that lock; a group that is not ready refuses every
        note before any is written.
        """
        app = self.app_instance
        try:
            scope_service = app.notes_scope_service
        except AttributeError:
            scope_service = None
        service = getattr(scope_service, "local_notes_service", None)
        change_keyword = getattr(scope_service, "change_local_note_keyword", None)
        resolve_profile = getattr(
            scope_service, "resolve_local_note_keyword_profile", None
        )
        user_id = self._library_notes_user_id()
        snapshot = self._library_note_session.snapshot
        open_id = snapshot.note_id if snapshot is not None else ""
        open_busy = snapshot is not None and (
            snapshot.dirty or snapshot.saving or snapshot.in_conflict
        )

        def write() -> tuple[str, list[str], list[str], list[str], list[str]]:
            if service is None or not callable(change_keyword):
                raise RuntimeError("bulk keyword changes are unavailable")
            changed: list[str] = []
            unchanged: list[str] = []
            failed: list[str] = []
            reasons: list[str] = []

            def note_failed(note_id: str, reason: str) -> None:
                failed.append(note_id)
                if reason and reason not in reasons:
                    reasons.append(reason)

            row = service.get_keyword_by_text(user_id, keyword)
            keyword_id = row.get("id") if isinstance(row, dict) else None
            # The receipt names the keyword as stored (matching ignores case).
            label = str(row.get("keyword") or keyword) if keyword_id else keyword
            resolved = None
            try:
                # Once, outside every note's transaction (TASK-34000.116).
                if callable(resolve_profile):
                    resolved = resolve_profile(user_id=user_id)
            except Exception as exc:  # noqa: BLE001 - counted, never raised
                logger.warning(
                    "Bulk keyword change refused before any note; error_type={}",
                    type(exc).__name__,
                )
                for note_id in note_ids:
                    note_failed(note_id, _bulk_keyword_refusal_reason(exc))
                return label, changed, unchanged, failed, reasons
            profile_kwargs = {} if resolved is None else {"resolved_profile": resolved}
            for note_id in note_ids:
                if note_id == open_id and open_busy:
                    note_failed(note_id, BULK_KEYWORD_OPEN_NOTE_BUSY)
                    continue
                try:
                    # One ``BEGIN IMMEDIATE`` Notes transaction (the save
                    # path's own, ``note_transaction``) PER NOTE. Immediate: a
                    # deferred read-then-write upgrade loses to any concurrent
                    # writer with SQLITE_BUSY_SNAPSHOT -- measured here as an
                    # OperationalError on the first run that raced the tree
                    # reload (TASK-34000.28 N-24's trap). Per note (PR #3423
                    # re-review N-1/N-2): one transaction around the whole
                    # run write-locked every ChaChaNotes table for its length
                    # (a concurrent ``add_note`` failed at once), and a note
                    # whose change raised after a write was committed
                    # half-done. ``resolved_profile``: no Sync v2 profile
                    # read in here (each used to pay about 0.12 s of them).
                    with service.note_transaction(user_id) as cursor:
                        linked = change_keyword(
                            user_id=user_id,
                            note_id=note_id,
                            keyword=label,
                            remove=remove,
                            cursor=cursor,
                            **profile_kwargs,
                        )
                except Exception as exc:  # noqa: BLE001 - counted, never raised
                    logger.warning(
                        "Bulk keyword change skipped one note; error_type={}",
                        type(exc).__name__,
                    )
                    note_failed(note_id, _bulk_keyword_refusal_reason(exc))
                    continue
                (changed if linked else unchanged).append(note_id)
            return label, changed, unchanged, failed, reasons

        try:
            (
                label,
                changed,
                unchanged,
                failed,
                reasons,
            ) = await self._run_library_service_call(write, isolate_in_worker=True)
        except Exception as exc:  # noqa: BLE001 - one normalized boundary
            logger.warning(
                "Bulk keyword change failed before any note; error_type={}",
                type(exc).__name__,
            )
            label, changed, unchanged, failed = keyword, [], [], list(note_ids)
            reasons = []
        finally:
            # Final review I-3: the one release; the in-place refresh below is
            # the owed reload (see ``_run_library_notes_bulk_move``).
            self._tree_reload_owed = False
            LibraryNotesController._release_library_notes_mutation(self)
        done = len(changed)
        receipt = (
            f"Removed '{label}' from {done} {_notes_noun(done)}"
            if remove
            else f"Added '{label}' to {done} {_notes_noun(done)}"
        )
        if unchanged:
            receipt += (
                f" · {len(unchanged)} did not have it"
                if remove
                else f" · {len(unchanged)} already had it"
            )
        if open_id and open_id in changed:
            # The editor's draft still lists the old keywords and its next
            # save would write them back; the note is not dirty (``open_busy``
            # above), so its session reopens from the database.
            self.run_worker(
                self._refresh_library_note_detail(open_id),
                exclusive=True,
                group="library_note_detail",
            )
        await self._finish_library_notes_bulk(
            receipt,
            tuple(failed),
            failed_verb="could not be changed",
            failed_reasons=tuple(reasons),
        )
    async def _finish_library_notes_bulk(
        self,
        receipt: str,
        failed: tuple[str, ...],
        *,
        failed_verb: str,
        failed_reasons: tuple[str, ...] = (),
    ) -> None:
        """Name the outcome, refresh the tree, and leave select mode on success.

        A partial failure keeps select mode with exactly the notes that did
        not change still checked, so the same action retries only those, and
        says so: in select mode the status line is hidden, so the count is
        also a warning toast. ``failed_reasons`` (PR #3423 re-review N-3)
        are the sentences saying why, in the order first met, after it.
        """
        state = self._notes_state
        state.select_actions_visible = False
        why = f". {' '.join(failed_reasons)}" if failed and failed_reasons else ""
        if failed and not state.select_mode:
            # The user left select mode (Escape) while the worker ran: name
            # what did not change, but check nothing behind a closed mode.
            receipt += f" · {len(failed)} {failed_verb}{why}"
            state.row_selection.clear()
            app = self.app_instance
            try:
                notify = app.notify
            except AttributeError:
                notify = None
            if callable(notify):
                notify(receipt, severity="warning", markup=False)
        elif failed:
            receipt += (
                f" · {len(failed)} {failed_verb} — still checked, so you can try again"
                f"{why}"
            )
            state.row_selection.clear()
            state.row_selection.select_all(failed)
            app = self.app_instance
            try:
                notify = app.notify
            except AttributeError:
                notify = None
            if callable(notify):
                notify(receipt, severity="warning", markup=False)
        else:
            state.select_mode = False
            state.row_selection.clear()
        state.notice = receipt
        if not self.is_mounted:
            return
        # Focus is still where the dialog returned it (Actions…) unless the
        # user moved it while the worker ran -- then it stays put. Otherwise
        # it goes, SYNCHRONOUSLY and before any resync, to the control whose
        # portable role survives them: Actions… while select mode stays,
        # else Done, whose ``select-toggle`` role is the "Select" the
        # recompose puts in its place. A deferred focus after the sync lost
        # to the tree reload's own captures: measured, focus ended in the
        # filter after every bulk Move (fix the role, not the timing).
        focused = self.focused
        if focused is None or getattr(focused, "id", "") == "library-notes-select-actions":
            target_id = (
                "library-notes-select-actions"
                if state.select_mode
                else "library-notes-select-toggle"
            )
            for target in self.query(f"#{target_id}").results(Button):
                if self.focused is not target:
                    self._library_notes_programmatic_focus_target = target
                    self.set_focus(target, scroll_visible=False)
        _sync_library_canvas(self, "notes")
        await self._refresh_library_notes_tree_in_place()
    async def _refresh_library_notes_tree_in_place(self) -> None:
        """Reload every loaded tree slice where it is, its rows kept on screen.

        The single-note mutations' own way (``_reconcile_library_notes_tree_
        mutation`` reloads exact slices over retained rows), applied to every
        loaded slice, since a bulk action touches many. A fresh visit
        (``_request_library_notes_tree_initial_load``) would clear the tree
        first: no rows until the pages land, and the toolbar's Select
        disabled meanwhile, which the focus replays then cannot land on.
        """
        screen = self._screen
        state = self._notes_state
        # Every loaded slice is the set a fresh visit requests (the roots and
        # the open folders), so this refresh is the reload a held-back visit
        # refresh owed (ruling T7-f) -- without clearing the rows first.
        self._tree_reload_owed = False
        screen._fence_library_notes_tree_mutation()
        lifecycle = state.tree_lifecycle_generation
        filter_state = state.tree_filter_state
        if state.filter.strip() and filter_state is not None:
            await screen._run_library_notes_filter(
                filter_state.query,
                offset=filter_state.start_offset,
                direction="target",
                navigation_generation=state.navigation_generation,
            )
            return
        for key in sorted(
            state.tree_branches,
            key=lambda value: (
                value.parent_id is not None,
                value.parent_id or "",
                value.slice_kind,
            ),
        ):
            branch = state.tree_branches.get(key)
            if branch is None:
                continue
            if state.tree_lifecycle_generation != lifecycle or not self.is_mounted:
                return
            await screen._load_library_notes_tree_slice(
                key,
                direction="target",
                offset=branch.start_offset,
                mutation_operation="bulk",
            )
    @on(Button.Pressed, "#library-note-back")
    async def handle_library_note_back(self, event: Button.Pressed) -> None:
        """Return the Library notes canvas from the editor to its list view.

        Args:
            event: Button press event emitted by the "‹ Back to list" action.
        """
        event.stop()
        await self._exit_library_note_editor_guarded()
    async def action_library_note_editor_back(self) -> None:
        """Escape: leave the note editor while honoring the dirty guard."""
        await self._exit_library_note_editor_guarded()
    @on(Button.Pressed, "#library-note-load-retry")
    def handle_library_note_load_retry(self, event: Button.Pressed) -> None:
        """Retry the current typed note-load failure without leaving Editor."""
        event.stop()
        note_id = self._selected_note_id
        if not note_id or self._library_notes_view != "editor":
            return
        self._library_note_load_state = "loading"
        self._library_note_load_message = ""
        self.run_worker(
            self._refresh_library_note_detail(note_id),
            exclusive=True,
            group="library_note_detail",
        )
        _sync_library_canvas(self, "notes")
    @on(Button.Pressed, "#library-note-context-delete")
    @on(Button.Pressed, "#library-note-delete")
    async def handle_library_note_delete(self, event: Button.Pressed) -> None:
        """Enter the inline delete-confirmation state for the open note.

        Deleting is destructive, so the first press only swaps the normal
        action row for a "Delete" / "Cancel" confirm affordance (mirroring
        ``handle_library_media_delete``); the actual service call only
        happens once the confirm button (``#library-note-delete-confirm``)
        is pressed. Before confirmation is shown, the coordinator atomically
        admits this exact note/session/version tuple so typing, Save, and a
        duplicate destructive action cannot race the user's decision.

        Flushes a dirty edit first (awaited) so the version the confirmed
        delete sends is never stale; an unsaved edit surviving the flush
        aborts entering the confirm state, same as Back and note-row selection.

        Args:
            event: Button press event emitted by the editor's "Delete" action.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        initiating_snapshot = self._library_note_session.snapshot
        if (
            initiating_snapshot is None
            or initiating_snapshot.note_id != self._selected_note_id
        ):
            return
        initiating_note_id = initiating_snapshot.note_id
        initiating_session_generation = initiating_snapshot.session_generation
        origin_context = self._library_note_context
        origin_preview = self._library_note_preview
        # The user is explicitly managing deletion now; disarm the legacy
        # blank-note GC path so it cannot race the admitted destructive flow.
        self._library_note_pending_blank_gc_id = None
        self._library_note_session_blank_id = None
        note_flush = await self._flush_library_note_save()
        if note_flush.kind is not NoteFlushOutcomeKind.PERMITTED:
            return
        snapshot = self._library_note_session.snapshot
        if (
            snapshot is None
            or snapshot.note_id != initiating_note_id
            or snapshot.session_generation != initiating_session_generation
            or snapshot.note_id != self._selected_note_id
            or self._library_notes_view != "editor"
        ):
            return
        admission_outcome = (
            await self._library_note_session.request_destructive_admission(
                DestructiveKind.DELETE,
                note_id=snapshot.note_id,
                session_generation=snapshot.session_generation,
                expected_version=snapshot.version,
            )
        )
        if (
            admission_outcome.kind is not DestructiveAdmissionOutcomeKind.ADMITTED
            or admission_outcome.admission is None
        ):
            self._library_note_shortcut_status = admission_outcome.message
            self._apply_library_note_presentation_state()
            return
        admission = admission_outcome.admission
        current = self._library_note_session.snapshot
        if (
            current is None
            or current.note_id != initiating_note_id
            or current.session_generation != initiating_session_generation
            or current.note_id != self._selected_note_id
            or self._library_notes_view != "editor"
        ):
            self._library_note_session.cancel_destructive(admission)
            return
        self._library_note_delete_origin_context = origin_context
        self._library_note_delete_origin_preview = origin_preview
        # task-32268: the prompt renders inside Info now, so focusing its
        # Cancel button scrolls that pane. Remember where the reader was so
        # Cancel puts them back there, not where the prompt happened to sit.
        context_owner = self._library_notes_scroll_owner("context")
        self._library_note_delete_origin_scroll = getattr(
            context_owner, "scroll_y", None
        )
        self._library_note_confirming_delete = True
        # task-32132: Delete is only reachable from Info, and the canvas
        # keeps Info showing while confirming -- forcing these off used to
        # snap the pane to Edit out from under the user. Leave the mode
        # exactly as the user left it; ``_restore_library_note_delete_
        # origin`` below is then a no-op restore, same as it always was.
        self._apply_library_note_presentation_state()
        # TASK-34000.13 (N-10): the prompt has just been switched on and has
        # no geometry until the next layout pass, so a plain ``focus()`` here
        # scrolled Info toward a box that measured nothing (live at 120x36
        # the user saw only the footer change). Reveal it after the refresh;
        # a timer is not an option (``set_timer(0)`` never fires).
        self.call_after_refresh(self._reveal_library_note_delete_prompt)

    def _reveal_library_note_delete_prompt(self) -> None:
        """Scroll Info to the whole delete prompt, then focus Cancel in place.

        Runs via ``call_after_refresh`` once the prompt has been laid out.
        The block is revealed as one unit so the copy AND both buttons sit
        inside Info's viewport (Delete stays above it when it fits); Cancel
        is then focused WITHOUT its own scroll so the viewport stays where
        the reveal put it instead of centring on the button. The origin
        offset captured before the prompt opened is untouched -- Cancel
        restores it (task-32268).
        """
        if not self._library_note_confirming_delete:
            return
        try:
            prompt = self.query_one("#library-note-delete-confirmation", Widget)
        except (NoMatches, QueryError):
            return
        if not prompt.display:
            return
        prompt.scroll_visible(animate=False, immediate=True, force=True)
        self._focus_library_note_control_in_place("#library-note-delete-cancel")

    def _focus_library_note_control(self, selector: str) -> None:
        """Focus one stable note control when its presentation is visible."""
        self._focus_library_control(selector)

    def _focus_library_note_control_in_place(self, selector: str) -> None:
        """Focus a note control without scrolling its pane (task-32268)."""
        try:
            self.query_one(selector, Widget).focus(scroll_visible=False)
        except (NoMatches, QueryError):
            return

    def _restore_library_note_context_scroll(self, offset: float | None) -> None:
        """Put the Info pane back on a remembered scroll offset (task-32268)."""
        if offset is None:
            return
        owner = self._library_notes_scroll_owner("context")
        if owner is None:
            return
        # ``immediate=True`` because the pane may still be animating toward
        # the prompt from the Cancel focus that opened it -- the default
        # defers this scroll past the next refresh, where that animation
        # wins. ``scroll_to`` force-stops the animation either way.
        owner.scroll_to(y=offset, animate=False, immediate=True)

    def _restore_library_note_delete_origin(self) -> None:
        """Leave confirmation and restore its stable source presentation."""
        origin_context = self._library_note_delete_origin_context
        origin_preview = self._library_note_delete_origin_preview
        origin_scroll = self._library_note_delete_origin_scroll
        self._library_note_shortcut_status = ""
        self._library_note_confirming_delete = False
        self._library_note_context = origin_context
        self._library_note_preview = origin_preview
        self._apply_library_note_presentation_state()
        if origin_context:
            # task-32268: the prompt shares Info's scroll now, so both the
            # Cancel focus on the way in and a Delete focus on the way out
            # would drag that pane. Focus without scrolling and put the
            # offset back where the reader had it, which is what
            # ``test_library_note_delete_captures_context_origin_before_
            # gated_flush`` has always meant by restoring the origin.
            self._focus_library_note_control_in_place(
                "#library-note-context-delete"
            )
            self._restore_library_note_context_scroll(origin_scroll)
        else:
            self._focus_library_note_control("#library-note-delete")
        self._library_note_delete_origin_context = False
        self._library_note_delete_origin_preview = False
        self._library_note_delete_origin_scroll = None

    @on(Button.Pressed, "#library-note-delete-cancel")
    def handle_library_note_delete_cancel(self, event: Button.Pressed) -> None:
        """Discard the pending delete confirmation and restore the normal action row.

        Args:
            event: Button press event emitted by the confirm affordance's
                "Cancel" action.
        """
        event.stop()
        admission = self._library_note_session.destructive_admission
        if admission is not None and not self._library_note_session.cancel_destructive(
            admission
        ):
            self._show_library_note_shortcut_refusal(
                "Delete is running — wait for it to finish."
            )
            return
        self._restore_library_note_delete_origin()
    async def _delete_library_note(self, admission: DestructiveAdmission) -> None:
        """Run one preclaimed Notes delete and always release its interlock."""
        try:
            await self._delete_library_note_claimed(admission)
        finally:
            LibraryNotesController._release_library_notes_mutation(self)
            if (
                self.is_mounted
                and self._library_notes_view == "list"
                and self._library_note_delete_receipt is not None
            ):
                # task-32539 AC#1/#2: the confirmation and the editor are both
                # gone by now, and focus was nowhere at all -- the next Tab
                # restarted at the toolbar's "New", leaving Undo (the one
                # recovery action on screen) seven stops away. Park on it.
                # The navigator footer tier names it, so Undo costs a single
                # Enter.
                #
                # This is the LAST sync of the delete flow, which is why the
                # intent lives here: ``queue_after_recompose`` REPLACES, so a
                # follow-up queued by the earlier sync in
                # ``_delete_library_note_claimed`` was evicted by this one
                # (the same eviction task-31567 hit on the media receipt).
                # The condition guarding this branch is exactly "a delete
                # succeeded and its receipt is showing".
                _sync_library_canvas(
                    self,
                    "notes",
                    then=partial(
                        self._focus_library_note_control,
                        "#library-notes-delete-undo",
                    ),
                )
    def _notify_library_note_delete_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed Library note delete.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")
    def handle_library_notes_notice_refresh(self, event: Button.Pressed) -> None:
        """Reload the tree a folder-conflict notice said was out of date.

        TASK-34000.28 (N-24): the notice's own next step. There is no
        receipt; the tree reloading is the answer.

        Args:
            event: Press event emitted by the notice's Refresh button.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            return
        self._library_notes_notice = ""
        self._library_notes_notice_refresh_offered = False
        self._request_library_notes_tree_initial_load()
        _sync_library_canvas(self, "notes", then=self._arm_library_list_entry_focus)
    @on(Button.Pressed, "#library-notes-delete-receipt-dismiss")
    def handle_library_note_delete_receipt_dismiss(self, event: Button.Pressed) -> None:
        """Dismiss the recovery receipt without changing persisted data.

        Args:
            event: Press event emitted by the receipt's Dismiss button.
        """
        event.stop()
        if self._library_notes_mutation_in_flight:
            return
        self._library_note_delete_receipt = None
        if self.is_mounted:
            _sync_library_canvas(
                self,
                "notes",
                then=self._arm_library_list_entry_focus,
            )
    @on(Button.Pressed, "#library-notes-trash-open")
    def handle_library_notes_trash_open(self, event: Button.Pressed) -> None:
        """Open the Trash view and reload it, so its rows are never stale.

        Args:
            event: Press event emitted by the "Recently deleted (N)" row.
        """
        event.stop()
        # Final review I-2: the open is a read -- a running import must not
        # swallow it (the view it opens answers every write with its reason).
        if LibraryNotesController._library_notes_writer_held(self):
            return
        self._library_notes_view = "trash"
        # TASK-34000.29 (N-29): the view opens on the newest deletions.
        self._trash_deletion_sequence = None
        self._library_notes_trash_page = 1
        # Review R2-1: the open owes focus to the first row (or, if its read
        # fails, to Retry) until the user's own input moves it.
        self._trash_focus_role = "trash-restore:0"
        self._trash_landing_settling = ""
        trash = self._library_notes_trash
        if trash is not None and trash.page != 1:
            # Review R0 m-7: never paint the page the last visit left behind.
            # Page 1's loading state first, then the read -- the Media
            # Trash's own entry (a fresh state, then ``request``). The total
            # stays, so the opener's count does not move; focus is owed to
            # the first row once the page lands.
            # Review R2-3: and no failure left from the last visit -- its
            # line would sit over "Loading…" and Retry re-read its page.
            self._library_notes_trash = dataclasses.replace(
                trash, rows=(), page=1, loading=True, retry_page=0
            )
            self._refresh_library_notes_trash(focus_role="trash-restore:0")
        else:
            self._refresh_library_notes_trash()
        self._apply_library_notes_footer_context()
        if self.is_mounted:
            _sync_library_canvas(
                self,
                "notes",
                then=lambda: self._focus_library_note_control(
                    "#library-notes-trash-delete-0" if getattr(getattr(self, "_library_notes_trash", None), "enrolled_server", False)
                    else "#library-notes-trash-restore-0"
                ),
            )

    @on(Button.Pressed, "#library-notes-trash-back")
    def handle_library_notes_trash_back(self, event: Button.Pressed) -> None:
        """Leave the Trash view for the notes list it was opened from.

        Args:
            event: Press event emitted by the Trash view's Back action.
        """
        event.stop()
        self._leave_library_notes_trash()

    def _leave_library_notes_trash(self) -> None:
        """The single exit from the Trash view -- Back and Escape share it."""
        self._library_notes_view = "list"
        self._trash_focus_role = ""
        self._trash_landing_settling = ""
        # Final review m-3: a page read queued under a Restore and then
        # abandoned by leaving is dropped -- its role must never fire on a
        # later, unrelated release.
        self._trash_reload_owed = ""
        # Review R0 m-7: the next visit starts on page 1, and the list view's
        # own reloads (a delete, a visit) read page 1 meanwhile.
        self._library_notes_trash_page = 1
        self._apply_library_notes_footer_context()
        if self.is_mounted:
            _sync_library_canvas(
                self,
                "notes",
                then=lambda: self._focus_library_note_control(
                    "#library-notes-trash-open"
                ),
            )

    @on(Button.Pressed, ".library-notes-trash-restore")
    def handle_library_notes_trash_restore(self, event: Button.Pressed) -> None:
        """Restore one row through the very seam the receipt's Undo uses.

        The Trash view is a second entry to the SAME recovery, not a second
        implementation of it: the pressed row is turned back into a
        ``LibraryNoteDeleteReceipt`` (a tombstone's own ``version`` is what
        ``restore_note`` expects) and handed to
        ``_undo_library_note_delete``, so the row returns to its folder or
        Unfiled through the tree reconciler and the rail count moves exactly
        as an Undo makes it move.

        Args:
            event: Press event emitted by one row's Restore button.
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            # Re-review NB-1: under an import the Trash is open (I-2), so say
            # why, on its row, as ``x`` does. A Restore behind another Notes
            # change stays as it was (TASK-34000.98).
            if not LibraryNotesController._library_notes_writer_held(self):
                button = getattr(event, "button", None)
                LibraryNotesController._say_library_notes_trash_busy(self, button)
            return
        button = event.button
        note_id = getattr(button, "note_id", "")
        if not note_id:
            return
        receipt = LibraryNoteDeleteReceipt(
            note_id=note_id,
            title=getattr(button, "note_title", "") or "Untitled",
            expected_version=int(getattr(button, "note_version", 0) or 0),
        )
        # TASK-34000.29 (ruling T8-d): where focus goes once the row is gone
        # -- the row now at this index, clamped -- unless the user's own
        # input moves it first (``_trash_focus_role``).
        prefix = "library-notes-trash-restore-"
        button_id = str(getattr(button, "id", "") or "")
        trash_focus = ""
        if button_id.startswith(prefix):
            trash_focus = f"trash-restore:{button_id.removeprefix(prefix)}"
            self._trash_focus_role = trash_focus
            self._trash_landing_settling = ""
        self._library_notes_mutation_in_flight = True
        self.run_worker(
            self._undo_library_note_delete(receipt, trash_focus=trash_focus),
            exclusive=True,
            group="library_note_mutation",
        )

    @on(Button.Pressed, ".library-notes-trash-delete")
    def handle_library_notes_trash_delete(self, event: Button.Pressed) -> None:
        """Ask before deleting one Trash row's note for good (TASK-34000.29 8b).

        The owner ruled "yes with confimration" (2026-10-29). ADR-055
        Pattern B: the house ``ConfirmationDialog`` names the note and says
        it cannot be undone (``markup=False``), opens on Cancel, and Escape
        is its Cancel. Nothing is written until Delete forever is pressed in
        it (ruling T8b-a).

        Args:
            event: Press of one row's Delete forever (or ``x`` on the row).
        """
        event.stop()
        if self._library_notes_mutation_fenced():
            # Review R0, m-5: say why on the Trash's own line, not silence.
            button = getattr(event, "button", None)
            LibraryNotesController._say_library_notes_trash_busy(self, button)
            return
        if LibraryNotesController._library_notes_purge_confirm_open(self):
            return
        button = event.button
        note_id = str(getattr(button, "note_id", "") or "")
        if not note_id:
            return
        title = str(getattr(button, "note_title", "") or "Untitled")
        version = int(getattr(button, "note_version", 0) or 0)
        prefix = "library-notes-trash-delete-"
        button_id = str(getattr(button, "id", "") or "")
        index = button_id.removeprefix(prefix) if button_id.startswith(prefix) else "0"
        try:
            service = self.app_instance.server_sync_service
        except AttributeError:
            service = None
        preview = getattr(service, "prepare_library_note_purge", None)
        try:
            db = self.app_instance.chachanotes_db
        except AttributeError:
            db = None
        trash = getattr(self, "_library_notes_trash", None)
        enrolled = getattr(trash, "enrolled_server", False)
        server_source = uses_server_notes_source(self)
        if callable(preview) and db is not None:
            if getattr(self, "_trash_purge_preview_pending", False):
                return
            self._trash_purge_preview_pending = True

            async def prepare():
                try:
                    target = getattr(trash, "enrolled_target", None)
                    if enrolled and target is None:
                        offer = None
                    elif enrolled:
                        offer = await preview(
                            db, note_id, version, expected_target=target
                        )
                    else:
                        offer = await preview(db, note_id, version)
                    shown = getattr(self, "_library_notes_trash", None)
                    try:
                        current_db = self.app_instance.chachanotes_db
                    except AttributeError:
                        current_db = None
                    if (
                        getattr(shown, "enrolled_server", False) != enrolled
                        or (
                            enrolled
                            and (
                                offer is None
                                or getattr(shown, "enrolled_target", None) != target
                                or not any(
                                    row.note_id == note_id and row.version == version
                                    for row in shown.rows
                                )
                            )
                        )
                        or current_db is not db
                        or uses_server_notes_source(self) != server_source
                    ):
                        self.app_instance.notify(
                            "The Notes library changed. Open Recently deleted again.",
                            severity="warning",
                        )
                        return
                    if (
                        self._library_notes_view == "trash"
                        and not self._library_notes_mutation_fenced()
                    ):
                        LibraryNotesController._show_note_purge_confirmation(
                            self,
                            note_id,
                            title,
                            version,
                            index,
                            button,
                            offer,
                        )
                except Exception as error:
                    from ...Sync_Interop.notes_purge_sync import PurgeUnavailable

                    message = (
                        str(error)
                        if isinstance(error, PurgeUnavailable)
                        else (
                            "Could not verify the deletion plan. Reconnect all required services and review the Note again."
                        )
                    )
                    if not uses_server_notes_source(self):
                        message += " Select the enrolled Server in Settings and reopen Recently deleted for cross-device deletion."
                    self.app_instance.notify(message, severity="warning", markup=False)
                finally:
                    self._trash_purge_preview_pending = False

            self.run_worker(
                prepare(), exclusive=True, group="library_note_purge_preview"
            )
            return
        if enrolled or server_source:
            self.app_instance.notify("The enrolled deletion service is unavailable.", severity="warning")
            return
        LibraryNotesController._show_note_purge_confirmation(
            self, note_id, title, version, index, button
        )

    def _show_note_purge_confirmation(
        self, note_id, title, version, index, button, offer=None
    ):
        # Imported here (ADR-097), as the Notes dialogs are.
        from ...Widgets.confirmation_dialog import ConfirmationDialog
        from ...Library.notes_purge_status import confirmation_text

        def answer(confirmed: bool | None) -> None:
            self._trash_purge_confirm_open = False
            if confirmed and offer is not None:
                self._confirm_library_notes_trash_delete(
                    note_id, title, version, index, offer=offer
                )
            elif confirmed:
                self._confirm_library_notes_trash_delete(note_id, title, version, index)
            else:
                self._cancel_library_notes_trash_delete(index)

        self._trash_purge_confirm_open = True
        self.app.push_screen(
            ConfirmationDialog(
                title=PURGE_CONFIRM_TITLE,
                message=confirmation_text(title, offer.plan)
                if offer is not None
                else purge_confirm_copy(
                    title,
                    kept_file=bool(getattr(button, "note_kept_file", False)),
                    server_copy=bool(getattr(button, "note_server_copy", False)),
                ),
                confirm_label=PURGE_CONFIRM_LABEL,
                cancel_label="Cancel",
                # Review R0, m-4: the commit held >=3 cells from Cancel.
                classes="destructive-confirm",
            ),
            answer,
        )

    def _library_notes_purge_confirm_open(self) -> bool:
        """Whether a Delete forever confirm is still up (review R0, m-8).

        A fast double ``x`` reaches the handler twice before the first
        confirm takes the screen; the second must not stack another. A
        confirm that left without answering (a quit flow popped it) no
        longer counts once it is off the screen stack.
        """
        if not getattr(self, "_trash_purge_confirm_open", False):
            return False
        stack = getattr(getattr(self, "app", None), "screen_stack", None)
        if stack is None:
            return True
        from ...Widgets.confirmation_dialog import ConfirmationDialog

        if any(isinstance(screen, ConfirmationDialog) for screen in stack):
            return True
        self._trash_purge_confirm_open = False
        return False

    def _say_library_notes_trash_busy(self, button: object = None) -> None:
        """Paint why a fenced Trash write did nothing, and owe its row.

        Review R0, m-5 (Delete forever); re-review NB-1 (Restore under an
        import). Another Notes change holds the single-writer interlock. The
        reason stays under the Trash's purpose line until the interlock is
        released (``_clear_library_notes_trash_busy``) or the page is read
        again. Polish-1b finishing pass (live, 2 of 10 runs): painting that
        line and clearing it at the release are syncs; one capturing while
        focus is parked on a pane grip fell back to the first row. So the
        row pressed (``button``, its Restore or Delete forever) is owed, as
        Cancel does. Residual R-3: the line names the action pressed last
        (a Restore says Restore waits; anything else, Delete forever).

        Args:
            button: The pressed row button, or ``None``.
        """
        button_id = str(getattr(button, "id", "") or "")
        restore = "library-notes-trash-restore-"
        notice = (
            RESTORE_BUSY_NOTICE if button_id.startswith(restore) else PURGE_BUSY_NOTICE
        )
        for prefix in (restore, "library-notes-trash-delete-"):
            if button_id.startswith(prefix):
                self._trash_focus_role = f"trash-restore:{button_id.removeprefix(prefix)}"
                self._trash_landing_settling = ""
        trash = getattr(self, "_library_notes_trash", None)
        if trash is None or trash.notice == notice:
            return
        self._library_notes_trash = dataclasses.replace(trash, notice=notice)
        if getattr(self, "is_mounted", False) and self._library_notes_view == "trash":
            _sync_library_canvas(self, "notes")

    def _clear_library_notes_trash_busy(self) -> None:
        """The interlock is free, so the busy reason no longer holds (m-5)."""
        trash = getattr(self, "_library_notes_trash", None)
        if trash is None or not getattr(trash, "notice", ""):
            return
        self._library_notes_trash = dataclasses.replace(trash, notice="")
        if (
            getattr(self, "is_mounted", False)
            and getattr(self, "_library_notes_view", "") == "trash"
        ):
            _sync_library_canvas(self, "notes")

    def _cancel_library_notes_trash_delete(self, index: str) -> None:
        """Cancel or Escape: nothing written, focus owed back to the row.

        The dialog's push withdrew every owed landing (suspend is a real-input
        site), and its close resumes the screen into a visit reload whose
        re-read recomposes the list; a capture taken while that recompose
        has focus parked on a pane grip falls back to the owed role, which
        was empty -- the first row. Owing the row the user pressed ``x`` on
        keeps them there.
        """
        if self._library_notes_view != "trash":
            return
        self._trash_focus_role = f"trash-restore:{index}"
        self._trash_landing_settling = ""

    def _confirm_library_notes_trash_delete(
        self, note_id: str, title: str, version: int, index: str, *, offer=None
    ) -> None:
        """Start the purge the confirm approved, under the Notes interlock.

        Focus is owed to the row that will take this one's place
        (``trash-restore:<index>``, clamped; ruling T8b-e), through the same
        record a Restore uses -- a real input since still wins.
        """
        if self._library_notes_view != "trash":
            return
        if self._library_notes_mutation_fenced():
            app = self.app_instance
            try:
                notify = app.notify
            except AttributeError:
                notify = None
            if callable(notify):
                notify(
                    "Nothing was deleted — another change to your notes is "
                    "still running.",
                    severity="warning",
                    markup=False,
                )
            return
        role = f"trash-restore:{index}"
        self._trash_focus_role = role
        self._trash_landing_settling = ""
        self._library_notes_mutation_in_flight = True
        self.run_worker(
            self._purge_library_note_from_trash(
                note_id, title, version, trash_focus=role, **({"offer": offer} if offer is not None else {})
            ),
            exclusive=True,
            group="library_note_mutation",
        )

    async def _purge_library_note_from_trash(
        self, note_id: str, title: str, version: int, *, trash_focus: str, offer=None
    ) -> None:
        """Commit the selected Note's scoped deletion and refresh the Trash view.

        For a local-only Note, lasting sync is asked at this moment (ruling
        T8b-c). On success: a notice (no receipt -- nothing can undo it),
        the list's own delete receipt for the same note dropped (its Undo
        would restore nothing), and the page re-read (clamped) with focus
        landing on the row that took this one's place. A refusal keeps the
        row and says why. A confirmed home plan retires file bindings and shows
        the enrolled replicas' acknowledgements through the Notes purge owner.

        PR #3423 review I-1: the runtime is resolved with
        ``_prepare_runtime``, never the non-constructing ``_runtime`` peek.
        The peek answers ``None`` -- "no lasting sync in this app" -- while
        the slot is empty, which it also is after a FAILED build, and the
        purge then deleted a note a sync folder still held. A build that
        could not say refuses here, before the purge is asked at all.
        """
        purged = False
        message = ""
        reload_page = False
        app = self.app_instance
        try:
            try:
                service = app.notes_scope_service
            except AttributeError:
                service = None
            purge_note = getattr(service, "purge_note", None)
            if not callable(purge_note):
                message = "Delete forever is unavailable."
            else:
                try:
                    if offer is not None:
                        from ...Library.notes_purge_status import progress_text
                        outcome = await offer.owner.confirm(offer)
                        self._trash_deletion_sequence = None
                        message = progress_text(outcome)
                        purged = outcome["state"] == "accepted"
                    else:
                        sync_runtime = await notes_sync_attention._prepare_runtime(self)
                        if sync_runtime is notes_sync_attention._COULD_NOT_SAY:
                            raise NotePurgeRefusedError(
                                reason_code="sync_unknown",
                                user_message=PURGE_REFUSED_SYNC_UNKNOWN,
                            )
                        purged = bool(
                            await self._run_library_service_call(
                                purge_note,
                                scope="local_note",
                                note_id=note_id,
                                version=version,
                                user_id=self._library_notes_user_id(),
                                sync_runtime=sync_runtime,
                            )
                        )
                    if not purged and offer is None:
                        message = "This note is no longer in Recently deleted."
                        reload_page = True
                except NotePurgeRefusedError as refused:
                    message = refused.user_message
                    reload_page = refused.reason_code == "not_deleted"
                except ConflictError:
                    message = (
                        "This deleted note changed elsewhere — refresh and try again."
                    )
                    reload_page = True
                except Exception as exc:  # noqa: BLE001 - degrade to a notice
                    # Metadata only: the frame holds the note's title.
                    logger.warning(
                        "Failed to delete a Library note forever; error_type={}",
                        type(exc).__name__,
                    )
                    message = "Could not delete this note forever."
        finally:
            LibraryNotesController._release_library_notes_mutation(self)
        # After the release, not before: the confirm's closing resumed the
        # screen while the purge held the interlock, so the visit reload it
        # owes runs in the release -- and its roleless Trash re-read, started
        # after this one, cancelled it (exclusive group) and the landing with
        # it (traced: focus arrived only through the fallback replay). Started
        # last, this read supersedes that one instead.
        if purged:
            receipt = self._library_note_delete_receipt
            if receipt is not None and receipt.note_id == note_id:
                self._library_note_delete_receipt = None
            self._refresh_library_notes_trash(focus_role=trash_focus)
        elif reload_page:
            self._refresh_library_notes_trash()
        try:
            notify = app.notify
        except AttributeError:
            notify = None
        if not callable(notify):
            return
        if purged:
            notify(message if offer is not None else purge_notice(title), markup=False)
        else:
            notify(message, severity="warning", markup=False)

    @on(Button.Pressed, "#library-notes-trash-previous")
    def handle_library_notes_trash_previous(self, event: Button.Pressed) -> None:
        """Read the Trash page before this one (TASK-34000.29, N-29).

        Args:
            event: Press event emitted by the Trash pager's Previous.
        """
        event.stop()
        self._page_library_notes_trash(-1, role="trash-previous")

    @on(Button.Pressed, "#library-notes-trash-next")
    def handle_library_notes_trash_next(self, event: Button.Pressed) -> None:
        """Read the Trash page after this one (TASK-34000.29, N-29).

        Args:
            event: Press event emitted by the Trash pager's Next.
        """
        event.stop()
        self._page_library_notes_trash(1, role="trash-next")

    @on(Button.Pressed, "#library-notes-trash-retry")
    def handle_library_notes_trash_retry(self, event: Button.Pressed) -> None:
        """Re-run the Trash read that failed (review R1 N-2, ruling T8-i).

        The same page the failed read asked for (a failed Next retries the
        next page). A read, so no interlock; under a running Restore it is
        queued like a page press (never under an import: final review I-2).
        Once it lands focus goes to the first row, or Back when the Trash is
        empty.

        Args:
            event: Press event emitted by the Trash failure line's Retry.
        """
        event.stop()
        trash = self._library_notes_trash
        if trash is not None:
            self._library_notes_trash_page = trash.retry_page or trash.page
        role = "trash-restore:0"
        self._trash_focus_role = role
        self._trash_landing_settling = ""
        if LibraryNotesController._library_notes_writer_held(self):
            self._trash_reload_owed = role
            return
        self._refresh_library_notes_trash(focus_role=role)

    def _page_library_notes_trash(self, step: int, *, role: str) -> None:
        """Move the Trash view one page and read it; focus follows the press.

        Paging is a read, so it never takes the Notes interlock. It does not
        START under one either: a press while a Restore holds it moves
        ``trash_page`` and is queued (``_trash_reload_owed``) for the
        release, which reads that page once -- the press is never dropped.
        Only the writer interlock queues it (final review I-2): a running
        import fences writes, not reads, and releases nothing a read could
        wait for. The target is counted from the page last ASKED for, so a
        second Next before the first page lands still moves on.

        Args:
            step: ``-1`` for Previous, ``1`` for Next.
            role: The pressed control's portable focus role.
        """
        trash = self._library_notes_trash
        if trash is None:
            return
        current = max(int(self._library_notes_trash_page or 1), 1)
        last = library_notes_trash_last_page(trash.total, trash.page_size)
        target = min(max(current + step, 1), last)
        if target == current:
            return
        self._library_notes_trash_page = target
        self._trash_focus_role = role
        self._trash_landing_settling = ""
        if LibraryNotesController._library_notes_writer_held(self):
            self._trash_reload_owed = role
            return
        self._refresh_library_notes_trash(focus_role=role)

    def _land_library_notes_trash_focus(self, role: str) -> None:
        """Put focus on a Trash role's control after its reload (T8-d).

        Through ``_restore_library_notes_focus_identity``, so the landing is
        marked programmatic (never read as the user's move). Skipped once the
        user's own input has moved focus since the press (it cleared
        ``_trash_focus_role``) or the Trash view has closed.

        TASK-34000.29 8b (ruling T8b-e, parked R4-1/R4-2). Every landing
        withholds the list's offset until its keep-in-view has run -- a
        Restore's (and a same-page) landing comes from its own canvas sync,
        not a page read's publish, so nothing raised the marker and a sync
        right after the landing replayed the new list's pre-layout offset
        over the landed row (R4-2). And a landing that runs for another role
        than the one settling means that one's ``then`` was replaced and will
        never run, so its marker is dropped (R4-1): left up, the next sync
        jumped the list back over the user's own wheel scroll.
        """
        if self._library_notes_view != "trash" or self._trash_focus_role != role:
            settling = getattr(self, "_trash_landing_settling", "")
            if settling and settling != role:
                self._trash_landing_settling = ""
            return
        if role.startswith("trash-restore:") or role in {"trash-previous", "trash-next"}:
            # Only a control IN the list (a row, the pager that is its last
            # row): Retry and Back sit above it, and withholding the list's
            # offset for them dropped the scroll the user had (measured: the
            # failed-Next Retry pin at 100x30 lost the pager below the fold).
            self._trash_landing_settling = role
        self._restore_library_notes_focus_identity(
            LibraryNotesFocusIdentity(
                stage="notes", region="trash", note_id=None, semantic_role=role
            )
        )
        # Review R2-2: a sync that lands while this read's recompose mounts
        # finds the new list as the scroll owner and replays its offset (0)
        # from ``call_after_refresh`` -- over a control this landing has
        # already focused, so nothing scrolled it back. The one place it is
        # settled: after those re-applies, the landed control is scrolled in.
        # Class-forwarded: the landing tests run it on a fake.
        self.call_after_refresh(
            partial(LibraryNotesController._keep_landed_trash_control_in_view, self),
            role,
        )

    def _keep_landed_trash_control_in_view(
        self, role: str, deferrals: int = 0, resync_waits: int = 0
    ) -> None:
        """Scroll a landed Trash control into view, if it still has focus.

        Only while the landing still stands: the owed role unchanged (a real
        input since clears it) and its control the focused widget -- a user's
        own move is never scrolled after. Either way the landing has settled,
        so the Trash list's offset is captured again (ruling T8-j).

        TASK-34000.29 8b (ruling T8b-e): one exception to "either way". A
        sync whose recompose prunes the landed control right after it landed
        leaves focus on Textual's reset landing (a pane grip) or on nothing,
        and that sync's own replay puts it back on the owed control a refresh
        later. Settling then dropped the marker under the replay, so a
        capture read the rebuilt list at offset 0 and re-applied it over the
        landed row below the fold (traced at 100x30: a Restore of the last
        row, one sync injected right after its landing). So while focus sits
        on that framework landing, the check is deferred -- a bounded number
        of times -- with the offset still withheld.

        PR #3423 rebase 21 (2026-11-24, traced under 8-way load): in all 57
        traced landings the check settled before its control had any layout
        -- the screen runs ``call_after_refresh`` callbacks before a
        recomposed list is laid out, and five refresh deferrals burned out in
        about 6 ms -- so the scroll did nothing; and a sync queued after the
        landing then replaced the row before any later scroll reached it (the
        last row purged below the fold, 2 of 48 instrumented runs). So the
        check waits for the screen's next LAYOUT pass instead (``_recheck_
        landed_trash_control_after_layout``): while the Trash's canvas has a
        Notes sync queued or a recompose running -- it will prune the control
        and its replay land the new one, so that wait has its own, larger
        bound (``_TRASH_LANDING_RESYNC_WAITS``) -- and, bounded, while the
        control has no layout yet or focus is parked. Fix round 1 (review
        M-1): no control to resolve (a recompose between its prune and its
        mount) waits on that canvas the same way instead of settling.

        Args:
            role: The landing's Trash role.
            deferrals: Layout passes spent waiting on the control itself.
            resync_waits: Layout passes spent waiting on the canvas.
        """
        in_view = self._library_notes_view == "trash" and self._trash_focus_role == role
        target = self._library_notes_trash_focus_target(role) if in_view else None
        focused = self.focused
        if in_view and (
            target is None
            or focused is target
            or _is_framework_focus_landing(self, focused)
        ):
            canvas = LibraryNotesController._library_notes_trash_canvas(self, target)
            rebuilding = (
                canvas is not None
                and resync_waits < _TRASH_LANDING_RESYNC_WAITS
                and (
                    canvas.has_pending_recompose_callback
                    # ``RecomposeCaptureGuard``'s flag: a separate mixin.
                    or getattr(canvas, "recompose_in_flight", False)
                )
            )
            unsettled = (
                target is not None
                and deferrals < _TRASH_LANDING_SETTLE_DEFERRALS
                and (focused is not target or not target.size)
            )
            if (rebuilding or unsettled) and (
                LibraryNotesController._recheck_landed_trash_control_after_layout(
                    self,
                    canvas,
                    role,
                    deferrals if rebuilding else deferrals + 1,
                    resync_waits + 1 if rebuilding else resync_waits,
                )
            ):
                return
        if getattr(self, "_trash_landing_settling", "") == role:
            self._trash_landing_settling = ""
        if target is None or focused is not target:
            return
        target.scroll_visible(animate=False, force=True, immediate=True)

    def _library_notes_trash_canvas(self, control: Any = None) -> Any:
        """The canvas that composes the Trash, where every Notes sync queues.

        With a control, its nearest ``PostRecomposeCallback`` ancestor (the
        Notes work pane today). Without one -- a recompose between pruning
        the Trash's controls and mounting new ones -- the canvas in Trash
        mode: the work pane, or ``#library-notes-canvas`` in the legacy
        compose that has no work pane. ``_sync_library_canvas`` queues its
        replay on exactly that canvas (``follow_up_canvas``).

        Args:
            control: A mounted Trash control, or ``None``.

        Returns:
            The canvas, or ``None`` when no canvas shows the Trash.
        """
        if control is not None:
            return next(
                (
                    node
                    for node in control.ancestors
                    if isinstance(node, PostRecomposeCallback)
                ),
                None,
            )
        for canvas in (
            self._library_compose_scoped_ref("#library-note-work-pane"),
            self._library_layout_ref("#library-notes-canvas"),
        ):
            if canvas is not None and canvas.mode == "trash":
                return canvas
        return None

    def _recheck_landed_trash_control_after_layout(
        self, canvas: Any, role: str, deferrals: int, resync_waits: int = 0
    ) -> bool:
        """Run a landing's keep-in-view again after the screen's next layout.

        Keyed on the canvas: it outlives the list it recomposes (the landed
        control's own list may be pruned first), and nothing else subscribes
        it to this signal. The callback only unsubscribes and queues the
        check; ``Signal.publish`` swallows a callback's error.

        Args:
            canvas: The canvas holding the landed control, or ``None``.
            role: The landing's Trash role.
            deferrals: The bounded waits on the control, this one included.
            resync_waits: The waits on the canvas, this one included.

        Returns:
            False when there is no running canvas to wait on: the caller
            settles at once.
        """
        if canvas is None or not canvas.is_running:
            return False
        signal = canvas.screen.screen_layout_refresh_signal

        def after_layout(_screen: object) -> None:
            signal.unsubscribe(canvas)
            self.call_later(
                partial(LibraryNotesController._keep_landed_trash_control_in_view, self),
                role,
                deferrals,
                resync_waits,
            )

        signal.subscribe(canvas, after_layout, immediate=True)
        return True

    def _refresh_library_notes_trash(self, *, focus_role: str = "") -> None:
        """Reload the soft-deleted snapshot the row and the view both read.

        Always starts a read. An in-flight one is SUPERSEDED, not a reason to
        drop this request: `exclusive=True` on the group cancels the running
        worker, so a read that began before a delete or restore committed can
        neither finish into the snapshot nor swallow the refresh that mutation
        asked for.

        Args:
            focus_role: A Trash role to land focus on once the page is
                painted (a Previous/Next press), or ``""`` for none.
        """
        loader = self._load_library_notes_trash
        if focus_role:
            loader = partial(loader, focus_role=focus_role)
        self.run_worker(loader, exclusive=True, group="library_notes_trash")

    @on(Button.Pressed, ".library-notes-deletion-navigation")
    def handle_library_notes_deletion_navigation(self, event: Button.Pressed) -> None:
        """Inspect a neighboring receipt or resume following the newest decision."""
        event.stop()
        trash = self._library_notes_trash
        if self._library_notes_view != "trash" or trash is None:
            return
        sequences = {
            "library-notes-deletion-older": trash.older_deletion_sequence,
            "library-notes-deletion-newer": trash.newer_deletion_sequence,
            "library-notes-deletion-latest": None,
        }
        if event.button.id in sequences:
            self._trash_deletion_sequence = sequences[event.button.id]
            self._refresh_library_deletion_progress()

    def on_enrolled_notes_purged(self, note_ids: tuple[str, ...]) -> None:
        """Retire a visible deleted Note, its Undo affordance and loaded Library rows."""
        if not note_ids:
            if self._library_notes_view == "trash" and getattr(
                self._library_notes_trash, "deletion_status", ""
            ):
                self._refresh_library_deletion_progress()
            return
        if self._selected_note_id in note_ids:
            self._reset_library_note_editor_state()
            _sync_library_canvas(self, "notes")
        receipt = self._library_note_delete_receipt
        if receipt is not None and receipt.note_id in note_ids:
            self._library_note_delete_receipt = None
        if self._library_notes_view == "trash":
            self._refresh_library_notes_trash()
        self.run_worker(
            self._refresh_library_notes_tree_in_place(),
            exclusive=True,
            group="library_note_purge_refresh",
        )

    def _refresh_library_deletion_progress(self) -> None:
        """Refresh the receipt for an open Trash view or an empty Trash opener."""
        try:
            sync_service = self.app_instance.server_sync_service
        except AttributeError:
            sync_service = None
        read_status = getattr(sync_service, "latest_library_note_purge", None)
        try:
            source_db = self.app_instance.chachanotes_db
        except AttributeError:
            source_db = None
        if (
            self.is_mounted
            and callable(read_status)
            and source_db is not None
            and (
                self._library_notes_view == "trash"
                or self._library_notes_trash.total == 0
            )
        ):
            self.run_worker(
                partial(
                    LibraryNotesController._load_library_deletion_progress,
                    self,
                    read_status,
                    source_db,
                    getattr(self, "_trash_deletion_sequence", None),
                ),
                exclusive=True,
                group="library_notes_deletion_progress",
            )

    async def _load_library_deletion_progress(
        self, read_status, db, sequence: int | None
    ) -> None:
        from ...Library.notes_purge_status import progress_text

        try:
            result = (
                await read_status(db)
                if sequence is None
                else await read_status(db, barrier_sequence=sequence)
            )
            message = progress_text(result) if result else ""
            receipt = (result or {}).get("barrier_sequence")
            if receipt is not None:
                message = f"Deletion {receipt} · {message}"
        except Exception:
            if self._library_notes_view != "trash":
                return
            message = "Cross-device deletion progress is unavailable."
            result = None
        trash = self._library_notes_trash
        try:
            current_db = self.app_instance.chachanotes_db
        except AttributeError:
            current_db = None
        if (
            self.is_mounted
            and current_db is db
            and trash is not None
            and getattr(self, "_trash_deletion_sequence", None) == sequence
        ):
            updated = dataclasses.replace(
                trash,
                deletion_status=message,
                selected_deletion_sequence=sequence,
                older_deletion_sequence=result.get("older_sequence")
                if result
                else None,
                newer_deletion_sequence=result.get("newer_sequence")
                if result
                else None,
            )
            if updated != trash:
                self._library_notes_trash = updated
                _sync_library_canvas(self, "notes")

    async def _read_library_notes_trash_page(
        self, list_deleted_notes: Any, page: int
    ) -> Mapping[str, Any] | None:
        """One ``list_deleted_notes`` read of ``page``; ``None`` on failure."""
        offset = (page - 1) * LIBRARY_NOTES_TRASH_PAGE_SIZE
        if uses_server_notes_source(self):
            try:
                control = self.app_instance.manual_sync_control_service
            except AttributeError:
                control = None
            read = getattr(control, "list_enrolled_notes_trash", None)
            if not callable(read):
                return None
            try:
                return await read(limit=LIBRARY_NOTES_TRASH_PAGE_SIZE, offset=offset)
            except Exception:
                logger.warning(
                    "The enrolled Notes Trash is unavailable (notes_sync_trash_unavailable)."
                )
                return None
        try:
            result = await self._run_library_service_call(
                list_deleted_notes,
                scope="local_note",
                user_id=self._library_notes_user_id(),
                limit=LIBRARY_NOTES_TRASH_PAGE_SIZE,
                offset=offset,
                isolate_in_worker=True,
            )
        except Exception:
            logger.opt(exception=True).warning("Failed to read the Library notes trash")
            return None
        return result if isinstance(result, Mapping) else None

    async def _read_library_notes_trash_purge_scope(
        self, items: Any
    ) -> Mapping[str, tuple[bool, bool]]:
        """What Delete forever would leave elsewhere, for this page (m-9).

        Read with the page, off the event loop, so the confirm can say it
        without a read of its own: ``{}`` (no clause) when it cannot be read.
        The runtime comes from the purge's own resolver (PR #3423 review
        I-1), so a runtime not built yet is built for the read; one that
        could not build adds no kept-file clause -- and its purge refuses.
        """
        app = self.app_instance
        try:
            service = app.notes_scope_service
        except AttributeError:
            service = None
        try:
            sync_state = app.sync_state_repository
        except AttributeError:
            sync_state = None
        read = getattr(service, "deleted_notes_purge_scope", None)
        if not callable(read):
            return {}
        note_ids = [
            str(item.get("id"))
            for item in items
            if isinstance(item, Mapping) and item.get("id")
        ]
        try:
            sync_runtime = await notes_sync_attention._prepare_runtime(self)
            if sync_runtime is notes_sync_attention._COULD_NOT_SAY:
                sync_runtime = None
            return dict(
                await read(
                    note_ids,
                    sync_runtime=sync_runtime,
                    sync_state=sync_state,
                )
            )
        except Exception:  # noqa: BLE001 - no clause; the guide says it
            return {}

    async def _load_library_notes_trash(
        self,
        *,
        page: int | None = None,
        focus_role: str = "",
    ) -> None:
        """Read one page of soft-deleted notes, degrading quietly.

        A failed Local read preserves its snapshot for retry. A failed enrolled
        read clears the previous account's rows and explains the unavailable view.

        TASK-34000.29 (N-29, ruling T8-d): ``page`` (default: the page the
        view is on) is read at ``offset=(page-1)*size`` and clamped READ-SIDE:
        when the total no longer reaches it -- a Restore emptied the last
        page, or notes were restored elsewhere -- the last page is read
        instead, once. The view is never left on an empty page.

        Args:
            page: The 1-based page to read; ``None`` re-reads ``trash_page``.
            focus_role: A Trash role to land focus on after the paint.
        """
        service = getattr(self.app_instance, "notes_scope_service", None)
        list_deleted_notes = getattr(service, "list_deleted_notes", None)
        enrolled_server = uses_server_notes_source(self)
        if not enrolled_server and not callable(list_deleted_notes):
            return
        requested = max(
            int(page if page is not None else self._library_notes_trash_page or 1), 1
        )
        def keep_the_painted_page(tried: int) -> None:
            if enrolled_server or uses_server_notes_source(self):
                # The previous page may belong to another account or the Local library.
                self._library_notes_trash = (
                    LibraryNotesTrashState(
                        enrolled_server=True,
                        notice="Recently deleted is unavailable. Check the selected account and Database Notes sync in Settings.",
                    )
                    if uses_server_notes_source(self) else None
                )
                if self.is_mounted:
                    _sync_library_canvas(self, "notes")
                return
            # Review R0 m-1: a failed read keeps the painted snapshot, so the
            # page the view asks for goes back to the one it shows -- left on
            # the target, the next Next counted from it and did nothing.
            # Review R1 N-2 (ruling T8-i): and the snapshot SAYS the read
            # failed -- the Trash paints one failure line and a Retry for the
            # page that failed, the Media Trash's own shape -- instead of
            # leaving "Loading…" up forever. ``None`` (never read) stays
            # ``None``: the opener row is not shown off a failed read.
            shown = self._library_notes_trash
            self._library_notes_trash_page = shown.page if shown is not None else 1
            if shown is None:
                return
            self._library_notes_trash = dataclasses.replace(
                shown, loading=False, retry_page=tried
            )
            if self.is_mounted and self._library_notes_view == "trash":
                # Review R2-1: focus goes to Retry, the Media Trash's rule --
                # through the owed record, so it only moves a landing still
                # owed by the press, open or Restore (a real input since
                # cleared it, and then focus stays where the user put it).
                land = None
                if self._trash_focus_role:
                    self._trash_focus_role = "trash-retry"
                    land = partial(self._land_library_notes_trash_focus, "trash-retry")
                _sync_library_canvas(self, "notes", then=land)

        # Class-forwarded: the loader's clamp tests run it on a fake.
        read_page = LibraryNotesController._read_library_notes_trash_page
        result = await read_page(self, list_deleted_notes, requested)
        if result is None:
            keep_the_painted_page(requested)
            return
        total = result.get("total")
        if isinstance(total, int):
            last = library_notes_trash_last_page(total)
            if requested > last:
                requested = last
                result = await read_page(self, list_deleted_notes, requested)
                if result is None:
                    keep_the_painted_page(requested)
                    return
                total = result.get("total")
        self._library_notes_trash_page = requested
        items = result.get("items") or ()
        # Class-forwarded: the loader's tests run it on a fake.
        purge_scope = (
            {}
            if enrolled_server
            else await LibraryNotesController._read_library_notes_trash_purge_scope(
                self, items
            )
        )
        if enrolled_server != uses_server_notes_source(self):
            keep_the_painted_page(requested)
            return
        trash = build_library_notes_trash_state(
            items,
            total=total if isinstance(total, int) else None,
            page=requested,
            purge_scope=purge_scope,
        )
        self._library_notes_trash = (
            dataclasses.replace(
                trash, enrolled_server=True, enrolled_target=result.get("target")
            )
            if enrolled_server
            else trash
        )
        LibraryNotesController._refresh_library_deletion_progress(self)
        if self.is_mounted:
            if focus_role:
                # Ruling T8-j: this landing settles from here until its
                # keep-in-view has run; no capture records the list's offset.
                self._trash_landing_settling = focus_role
            else:
                # Review R0 (the R4 residual): a read with no landing of its
                # own replaces the ``then`` of any landing whose keep-in-view
                # has not run -- that one never runs now, and its marker,
                # left up, withheld the list's offset until the next input.
                self._trash_landing_settling = ""
            _sync_library_canvas(
                self._screen,  # A late Trash repaint needs the screen's entry-focus retry.
                "notes",
                then=(
                    partial(self._land_library_notes_trash_focus, focus_role)
                    if focus_role
                    else None
                ),
            )

    async def _undo_library_note_delete(
        self,
        receipt: LibraryNoteDeleteReceipt,
        *,
        trash_focus: str = "",
    ) -> None:
        """Undo one delete through ``NotesScopeService.restore_note``.

        Args:
            receipt: The deleted note's recovery identity.
            trash_focus: The pressed Restore's role when the Trash view's
                Restore asked: focus stays on the trash list (ruling T8-d), on
                the row now at the restored index, instead of seeking the
                note's tree row in the list pane beside it.
        """
        restored_record: Mapping[str, Any] | None = None
        failure_message = ""
        try:
            service = getattr(self.app_instance, "notes_scope_service", None)
            restore_note = getattr(service, "restore_note", None)
            if not callable(restore_note):
                failure_message = "Note restore is unavailable."
            else:
                try:
                    result = await self._run_library_service_call(
                        restore_note,
                        scope="local_note",
                        note_id=receipt.note_id,
                        version=receipt.expected_version,
                        user_id=self._library_notes_user_id(),
                        isolate_in_worker=True,
                    )
                    if (
                        isinstance(result, Mapping)
                        and self._source_record_id(result) == receipt.note_id
                    ):
                        restored_record = result
                    else:
                        failure_message = "The note could not be restored."
                except ConflictError:
                    failure_message = (
                        "This deleted note changed elsewhere — refresh and try again."
                    )
                except Exception as exc:  # noqa: BLE001 - degrade to a notice
                    # task-32299: metadata only, by review. This is a
                    # REVIEWED_METADATA_ONLY diagnostic (Tests/Architecture/
                    # test_persistent_diagnostic_inventory.py) and the frame
                    # holds the note record, so it keeps the error TYPE and
                    # not the traceback the log-file sink would render locals
                    # into.
                    logger.warning(
                        "Failed to restore a Library note; error_type={}",
                        type(exc).__name__,
                    )
                    failure_message = "Could not restore this note."

            if restored_record is not None:
                # TASK-32633 slice (N-03): the restore resolves the deletion
                # review a Delete raised; the hint re-plans the held root.
                await notes_sync_attention.signal_library_note_lasting_sync(self, receipt.note_id)
                self._append_library_note_source_record(restored_record)
                if self._library_note_delete_receipt == receipt:
                    self._library_note_delete_receipt = None
                # TASK-34000.28 (N-24): a folder-conflict notice used to
                # outlive a successful Undo until restart.
                if getattr(self, "_library_notes_notice_refresh_offered", False):
                    self._library_notes_notice = ""
                    self._library_notes_notice_refresh_offered = False
                # task-32144: the row has left the tombstones, so the
                # "Recently deleted (N)" count and the Trash view's own rows
                # both have to move -- here, in the ONE seam both Undo and
                # the Trash view's Restore commit through.
                self._refresh_library_notes_trash()
            else:
                self._notify_library_note_delete_warning(
                    failure_message or "Could not restore this note."
                )
        finally:
            LibraryNotesController._release_library_notes_mutation(self)
            if self.is_mounted:
                if restored_record is not None:
                    # task-32124: the folder tree is projected from paged
                    # branch state, not from the flat source records the
                    # restore just patched, so re-syncing the canvas alone
                    # brought the rail count back without the row. Reuse the
                    # seam a create already commits through -- a restore is
                    # "this note exists again" -- rather than adding a second
                    # refresh mechanism. It reloads exactly the affected
                    # branches (the note's folders, plus Unfiled) and selects
                    # the restored placement.
                    #
                    # NOT the deep-link locator: repainting the canvas here
                    # removes the receipt the pressed Undo button lives in,
                    # and the focus move that follows is read as user intent
                    # (`on_descendant_focus`), which supersedes the locator's
                    # navigation before its first await returns. Proved live:
                    # the count returned to 10 and the row never came back.
                    await self._reconcile_library_notes_tree_mutation(
                        "note_create",
                        {"note_id": receipt.note_id},
                        before=None,
                        result=restored_record,
                    )
                    identity = LibraryNotesFocusIdentity(
                        stage="notes",
                        region="navigator",
                        note_id=receipt.note_id,
                        semantic_role=f"note-row:{receipt.note_id}",
                    )
                    finish = partial(
                        self._restore_library_notes_focus_identity, identity
                    )
                    if trash_focus and self._library_notes_view == "trash":
                        finish = partial(
                            self._land_library_notes_trash_focus, trash_focus
                        )
                else:
                    finish = partial(
                        self._focus_library_note_control,
                        "#library-notes-delete-undo",
                    )
                _sync_library_canvas(self, "notes", then=finish)
    def _notify_library_note_missing_warning(self) -> None:
        """Surface a quiet warning when an opened note is no longer available.

        Used by ``_refresh_library_note_detail`` when the fetched detail
        resolves to nothing -- the note was deleted elsewhere, or the row
        pressed was already a stale ghost row.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify("That note is no longer available.", severity="warning")
    @on(Button.Pressed, "#library-notes-create-blank")
    def handle_library_notes_create_blank(self, event: Button.Pressed) -> None:
        """Create a blank local note from the in-canvas Create view.

        Args:
            event: Button press event emitted by the "Blank note" action.
        """
        event.stop()
        self._start_library_blank_note()

    def _start_library_blank_note(self) -> None:
        """Commit and open one blank note, from the button or from the key.

        task-32356: the Blank note button and ``action_library_notes_new``
        (`n`/`ctrl+n`) are the same create, so they share one body rather
        than growing a second copy that can drift from the create token and
        the mutation interlock.
        """
        create_token = self._begin_library_note_create()
        if create_token is None:
            return
        self.run_worker(
            self._create_library_note(
                title=LIBRARY_NOTE_BLANK_SEED_TITLE,
                content="",
                create_token=create_token,
                blank=True,
            ),
            exclusive=True,
            group="library_note_mutation",
        )
    @on(Button.Pressed, ".library-notes-template-row")
    def handle_library_notes_create_template(self, event: Button.Pressed) -> None:
        """Create a local note pre-filled from the pressed template row.

        Args:
            event: Button press event emitted by a template row button.
        """
        event.stop()
        template_key = str(getattr(event.button, "template_key", "") or "")
        from tldw_chatbook.Event_Handlers.notes_events import NOTE_TEMPLATES

        template = NOTE_TEMPLATES.get(template_key)
        title, content = self._library_note_template_fields(template)
        # Templates carry keywords ("meeting, notes") that the standalone
        # screen applies on create. Preserve the raw shape until the shared
        # lossless validator can either accept it or surface a typed veto.
        keywords: Any = ""
        if isinstance(template, Mapping):
            keywords = template.get("keywords", "")
        create_token = self._begin_library_note_create()
        if create_token is None:
            return
        self.run_worker(
            self._create_library_note(
                title=title,
                content=content,
                keywords=keywords,
                create_token=create_token,
            ),
            exclusive=True,
            group="library_note_mutation",
        )
    @on(Button.Pressed, "#library-notes-create-back")
    async def handle_library_notes_create_back(self, event: Button.Pressed) -> None:
        """Leave Create without creating anything."""
        event.stop()
        if self._library_note_create_running:
            return
        self._library_note_create_status = ""
        await self._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
    def _finish_library_note_create(
        self, create_token: str, *, status: str = ""
    ) -> bool:
        """Finish only the still-current Create attempt."""
        if create_token != self._library_note_create_token:
            return False
        self._library_note_create_running = False
        LibraryNotesController._release_library_notes_mutation(self)
        self._library_note_create_status = status
        return True
    @on(Button.Pressed, "#library-note-discard-new")
    def handle_library_note_discard_new(self, event: Button.Pressed) -> None:
        """Discard only the coordinator-certified untouched new note."""
        event.stop()
        create_token = self._library_note_session.untouched_create_token
        if create_token is None or self._library_notes_mutation_in_flight:
            return
        self._library_notes_mutation_in_flight = True
        self.run_worker(
            self._discard_new_library_note(create_token),
            exclusive=True,
            group="library_note_mutation",
        )
    async def _discard_new_library_note_claimed(self, create_token: str) -> None:
        """Delete one untouched create through typed destructive admission."""
        snapshot = self._library_note_session.snapshot
        if snapshot is None:
            return
        admission_outcome = (
            await self._library_note_session.request_destructive_admission(
                DestructiveKind.DISCARD_NEW_NOTE,
                note_id=snapshot.note_id,
                session_generation=snapshot.session_generation,
                expected_version=snapshot.version,
                create_token=create_token,
            )
        )
        if (
            admission_outcome.kind is not DestructiveAdmissionOutcomeKind.ADMITTED
            or admission_outcome.admission is None
        ):
            self._library_note_shortcut_status = ""
            self._apply_library_note_presentation_state()
            return
        admission = admission_outcome.admission
        self._apply_library_note_presentation_state()
        if not self._library_note_session.mark_destructive_running(admission):
            self._library_note_session.cancel_destructive(admission)
            self._library_note_shortcut_status = ""
            self._apply_library_note_presentation_state()
            return
        self._apply_library_note_presentation_state()

        service = getattr(self.app_instance, "notes_scope_service", None)
        delete_note = getattr(service, "delete_note", None)
        deleted = False
        if callable(delete_note):
            try:
                deleted = bool(
                    await self._run_library_service_call(
                        delete_note,
                        scope="local_note",
                        note_id=admission.note_id,
                        version=admission.expected_version,
                        user_id=self._library_notes_user_id(),
                        isolate_in_worker=True,
                    )
                )
            except Exception:
                logger.opt(exception=True).warning(
                    f"Failed to discard new Library note {admission.note_id!r}."
                )
        self._library_note_session.finish_destructive(admission, success=deleted)
        self._library_note_shortcut_status = ""
        if not deleted:
            self._notify_library_note_delete_warning(
                "Could not discard this new note. Try again."
            )
            self._apply_library_note_presentation_state()
            return

        self._dispatch_database_note_identity_cleared()
        self._reset_library_note_editor_state()
        self._library_selected_row_id = LIBRARY_ROW_BROWSE_NOTES
        self._library_notes_filter = ""
        self._library_notes_filter_records = None
        self._library_notes_filter_generation += 1
        self._library_notes_tree_filter_state = None
        self._remove_library_note_source_record(admission.note_id)
        if self.is_mounted:
            await self._reconcile_library_notes_list_canvas()
    def _notify_library_note_create_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed Library note create.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")


# --- BEGIN generated notes-controller-state shims ---
# Permanent, not a cleanup-PR deletion target -- same reasoning as
# `LibraryMediaController`'s own identical block: the byte-for-byte canon
# (recipe SS1) forbids editing a moved body, so the attribute names those
# bodies already use have to keep resolving through *something*. Exposes
# every `LibraryNotesState` field under its original flat name via task 1's
# single-source `notes_state_shim_attr()` -- FOUR prefix families
# (`_library_notes_` default, `_library_note_` singular, `_library_file_notes_`
# for the Folder-Files group, bare `_` for `selected_note_id`).
for _lnc_field in dataclasses.fields(LibraryNotesState):
    setattr(
        LibraryNotesController,
        notes_state_shim_attr(_lnc_field.name),
        property(
            lambda self, _n=_lnc_field.name: getattr(
                self._notes_state_accessor(), _n
            ),
            lambda self, value, _n=_lnc_field.name: setattr(
                self._notes_state_accessor(), _n, value
            ),
        ),
    )
del _lnc_field
# --- END generated notes-controller-state shims ---
