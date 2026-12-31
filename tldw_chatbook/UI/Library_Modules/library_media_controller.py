"""Library Media canvas controller.

Controller PR of the Media extraction series (wave-7 task 2 of
``.superpowers/sdd/2026-09-06-library-decomposition-wave7-media``; media
series 2/3; recipe: ``backlog/docs/library-decomposition-recipe.md``;
``library_prompts_controller.py`` -- the largest prior single-cluster move
-- is the template this mirrors in shape). Owns the Media cluster: the list
canvas's browse/filter/sort/pager/selection surface, the reader/viewer
(content body, find, highlights, reading progress, image previews, the
adaptive reader shell and its return-settlement machinery), the Trash view,
the bulk Analyze run, and the console/chat handoff.

**Cluster derivation.** An ``ast`` census of every ``LibraryScreen`` class-body method
whose name contains ``"media"`` (case-insensitive), run fresh at this task's own
execution time (the recipe's "never trust a carried-over count" rule, §6): **251 raw
``FunctionDef`` matches, 251 unique names** -- no property/setter-pair gap. Of those, 79
carry an ``@on`` decorator, 12 are ``action_*``, 5 are ``@staticmethod``, **0 are
``@work``**, and -- re-verifying task 1's claim rather than trusting it -- **0 are
``on_<message>`` name-dispatched handlers**, so §4's third whitelist member (the one the
plan predicted "will bite media") is inert here. The only ``on_[a-z]`` methods on the
class are 10 Textual lifecycle hooks and the 7 prompts-owned
``on_prompt_block_editor_*``.

Two completeness checks ran alongside the census:

- a decorator scan for any NON-media-named method carrying a
  ``#library-media*``/``.library-media*``/``*Media*`` ``@on`` selector:
  **zero**;
- a reverse call-graph fixpoint for NON-media-named methods whose every
  in-class caller is (transitively) media-named -- the "bare-named cluster member" shape
  the conversations exemplar's own ``_conversation_records`` miss made the recipe warn
  about. This one is NOT zero: it returns **17 names, every one of them a review-set
  member** (``_review_*``, ``_walk_active_review_set``, ``_activate_review_set``,
  ``_create_and_open_review_set``, ``_collect_review_*``, ``_push_review_set_picker``,
  ``_order_selected_review_pairs``, ``_toggle_reviewed_unguarded``,
  ``_active_review_set_banner``). **All 17 are deliberately NOT moved**, and the reason
  is the One Home Rule rather than a hazard: review sets are a FEATURE FAMILY of ~25
  methods that straddles the media/shell boundary, not a media sub-cluster. Eight more
  of its members (``_review_set_service``, ``_review_set_live_ids``,
  ``_notify_review_set``, ``_review_set_active``, ``_active_review_progress``,
  ``_active_review_loaded_at_last``, ``_review_footer_entries``,
  ``_maybe_auto_resume_review_set``/``_cancel_pending_review_set_resume``) are called by
  SHELL methods -- ``check_action``, ``_library_route_shortcuts_for_current_state``,
  ``_select_library_rail_row_after_source_admission``, ``_open_library_item_by_id`` --
  so moving the media-reachable subset would split one family across two homes, exactly
  the split task 1's own BLOCKED ruling on ``_library_pending_list_entry_media_return``
  refused at the field level. The five movers that call into the family reach it through
  named late-binding dependencies instead. (The same fixpoint run WITHOUT first removing
  the two media-NAMED generic dispatchers, ``_toggle_library_media_reader_pane`` and
  ``request_library_media_layout_refresh``, returns 31 names -- it drags in the whole
  shared reader-preference machinery, including three OTHER subsystems'
  ``_mirror_library_*_reader_preference`` methods. That contamination is why the
  dispatchers are removed from the seed first, and it is worth recording: an uncritical
  bare-name fixpoint over a cluster that owns a generic dispatcher will claim half the
  screen.)

**Single vs. split controller: SINGLE, decided by connected components, not by feel.**
The plan made the split decision a real one this wave ("at ~244 methods a single
controller would be ~8-9k lines"). Building the ``self.<name>`` reference graph among
all 251 candidates yields **one connected component of 213 names plus 28 isolated
singletons and four small 2-3 member components**; adding an edge between any two
candidates that touch the same ``LibraryMediaState`` field collapses that to **one
component of 238 plus 11 singletons**. There is no second component of any size, so
there is no seam to split on. The plan's own candidate seam (browse/viewer vs
trash/maintenance) was probed directly and does not hold: the 35 trash-named candidates
carry **16 cross-call edges** to the rest and share **6 media state fields** with it,
and only 20 of the 140 movers are trash-named -- a second controller for 20 methods,
still coupled through six shared fields, buys nothing the ratchet's per-file governance
does not already give. The feared size did not materialise either: the hazard exclusions
below remove 111 of the 251 candidates, so the 140 that move carry **3,166 source
lines** of body, putting this file within a few hundred lines of
``library_prompts_controller.py``'s 4,998 rather than at 8-9k.

**111 of the 251 candidates excluded, not moved (140 move):**

1. **73 unbound-fake-self test-bypass exclusions** (recipe §3's first
   documented shape, and by far the largest population any subsystem has
   produced -- the export series' own forward note, "expect this shape to
   scale with how much a subsystem's tests favor unbound-``SimpleNamespace``
   unit-style calls over full-harness ones", measured). Found by an ``ast``
   census over ALL of ``Tests/`` (never a ``-k``-filtered subset, per the
   seventh shape's filter-blindness rule) for every reference to
   ``LibraryScreen.<cluster-name>``, in four shapes:
   - **49 names / 132 sites** called directly as
     ``LibraryScreen.<name>(fake, ...)`` (``test_library_multiselect_media.py``,
     ``test_library_media_trash.py``, ``test_library_media_reader_flow.py``,
     ``test_review_set_walker.py``, ``test_library_shell.py``,
     ``test_library_media_bulk_delete_real_db.py``);
   - **34 names** bound onto a ``SimpleNamespace`` fake as
     ``types.MethodType(LibraryScreen.<name>, fake)`` / ``_press(fake,
     LibraryScreen.<name>)`` / ``LibraryScreen.<name>.__get__(fake)``;
   - **12 names** dispatched by STRING through a
     ``for name in ("...", ...): setattr(fake, name, types.MethodType(
     getattr(LibraryScreen, name), fake))`` loop -- the quoted-string
     spelling §3 requires every census to search for independently of the
     call that consumes it (``test_library_multiselect_media.py:2515``,
     ``:2734``; ``test_library_media_reader_flow.py:1362``);
   - a bare-``LibraryScreen.<name>`` reference in DOCSTRING PROSE
     (``test_local_media_reading_service.py``) is the one false positive the line-based
     pass produced and the ``ast`` pass rejected -- recorded because the line-based and
     ``ast`` passes were reconciled name-for-name rather than assumed to agree.

   All 73 stay on ``LibraryScreen``, UNMOVED, full-bodied -- the recipe's established
   accommodation (leave the method real; a mover reaches it, where needed, through a
   named late-binding dependency that re-reads ``screen.<name>`` at call time, which is
   why every fixture above keeps working unmodified after this move).

2. **16 instance-attribute-monkeypatch exclusions** (recipe §3's second
   shape). Each is patched on a REAL, ``__init__``-constructed ``LibraryScreen``
   instance -- eight via ``monkeypatch.setattr(screen, "<name>", ...)``
   (``_arm_library_media_return_settlement``, ``_focus_library_media_grip_if_current``,
   ``_library_media_content_signature``, ``_library_media_layout_signature``,
   ``_library_media_settlement_tree``, ``_open_selected_media_handoff``,
   ``_reconcile_library_media_stage_presentation``, ``_request_library_media_browse``)
   and eight more via a bare ``screen.<name> = ...`` assignment. The governing rule is
   recipe §3's OPENING one, not a narrower dependency test: a name a test patches on a
   real ``LibraryScreen`` keeps its whole in-cluster call graph screen-routed until that
   subsystem's cleanup PR retargets the fixtures. Under a mover-caller map re-derived at
   the parent tree, **9 of the 16 do have a direct MOVER calling them as
   ``self.<name>(...)``** -- ``_arm_library_media_return_settlement``,
   ``_library_media_content_signature``, ``_library_media_layout_signature``,
   ``_library_media_settlement_tree``, ``_open_selected_media_handoff``,
   ``_reconcile_library_media_stage_presentation``, ``_request_library_media_browse``,
   ``_sync_library_media_browse_state``, ``_sync_library_media_trash_state`` -- so for
   those the patch is directly bypassable by a moved body. The other **7**
   (``_analyze_one_library_media_item``, ``_exit_library_media_select_mode``,
   ``_focus_library_media_grip_if_current``, ``_library_media_unanalyzed_ids``,
   ``_notify_library_media_analysis_warning``, ``_request_library_media_type``,
   ``_start_library_media_analyze``) have only EXCLUDED in-cluster callers today, so
   they are held by §3's conservative rule rather than by a demonstrated bypass --
   correct as exclusions, and MOVE candidates for a later series once their fixtures
   retarget. An earlier draft of this paragraph asserted the narrower condition for all
   16; it was false for those 7 and is corrected here rather than left as precedent.

3. **8 source-census exclusions** -- the shape recipe §3 records as "a
   hardcoded-file-path census, not a monkeypatch bypass, ships red", here in
   its ``inspect.getsource`` spelling. At wave 7,
   ``test_library_multiselect_media.py::test_every_media_mutation_claims_
   the_interlock_at_one_audited_seam`` asserted that the source of
   ``LibraryScreen._claim_library_media_mutation`` contained the flag-claim
   assignment (``bulk_delete_in_flight`` set to ``True`` on
   ``self._media_state``) AND, for each of SIX named
   handlers, ``"_claim_library_media_mutation" in inspect.getsource(handler)``
   -- assertions a one-line delegator's source empties. It also asserted that
   ``inspect.getsource(library_screen_module)`` contained EXACTLY ONE
   whitespace-tolerant regex match for that flag-claim assignment, and one
   for the shared worker-group literal; both sites lived
   inside ``_claim_library_media_mutation`` (``library_screen.py:15062``/
   ``:15066`` at that wave's tip; task 3 retargeted seam and guard together),
   which this exclusion kept in place, so both counts stayed at 1.
   ``test_review_set_walker.py:1292`` (``inspect.getsource(
   LibraryScreen.handle_library_media_row)``) was the eighth. Five of the
   eight were independently excluded as unbound-fake-self anyway;
   ``handle_library_media_edit_save`` was excluded by this class alone.
   **Today** (TASK-36952.3.2 moved the seam and four of the six handlers to
   this class, and TASK-36952.3.4 the two Trash handlers), the guard reads
   the source of ``LibraryMediaController._claim_library_media_mutation`` and
   of all six handlers on ``LibraryMediaController``:
   ``handle_library_media_bulk_delete_confirm``,
   ``handle_library_media_bulk_delete_undo``,
   ``handle_library_media_delete_confirm``,
   ``handle_library_media_edit_save``,
   ``handle_library_media_trash_restore`` and
   ``handle_library_media_trash_delete_confirm``. Its
   two regex counts run over the screen module's source plus this module's,
   and each finds exactly one site, both inside this class's
   ``_claim_library_media_mutation``.

4. **4 module-globals-coupling exclusions** (recipe §3's oldest shape,
   restated as the eighth numbered shape's mechanical census). The census ran
   to completion: all **71 bare module-global names** the 140 mover
   bodies read, crossed against every ``library_screen``-scoped patch shape
   (direct-attribute, fully-qualified string, two-argument
   ``monkeypatch.setattr``/``patch.object``) across ALL of ``Tests/``, under
   every alias tests actually import the module as -- ``library_screen``,
   ``library_screen_module``, ``library_module``, ``screen_module``, the list
   DERIVED by ``ast`` rather than assumed, per wave-5 task 3's own lesson.
   **The census had to be redone by ``ast``:** a first, line-anchored pass
   scored ``resolve_ingest_analysis_provider`` at ZERO hits because its five
   real patch sites spell the module alias and the name on DIFFERENT LINES of
   a multi-line ``monkeypatch.setattr(...)`` call. 13 names had hits; each
   hitting test was read:
   - ``chat_api_call`` -> **ACTIVE**. ``test_library_shell.py:10555`` patches
     ``library_screen_module.chat_api_call`` with a recorder, presses the real
     ``#library-media-analysis-generate`` button and asserts
     ``dispatched.get("api_endpoint") == "openai"``. Moved,
     ``_dispatch_library_media_analysis``'s own import would win, nothing
     would be recorded, and the assertion would fail loudly.
     ``_dispatch_library_media_analysis`` excluded.
   - ``analysis_unavailable_reason`` / ``resolve_ingest_analysis_provider``
     -> **ACTIVE** (8 and 5 sites). ``test_library_ingest_analyze_skipped.py``'s
     ``_ready_provider``/``_unready_provider`` patch them and drive a REAL
     pilot whose action-visibility gate is the patched reason;
     ``test_library_media_render_fixes.py`` patches both around real screens
     five more times. ``_library_media_analysis_provider_reason`` and
     ``handle_library_media_analysis_generate`` excluded.
   - ``build_library_media_viewer_state`` -> **ACTIVE**.
     ``test_library_media_reader_no_change_sync_t22208.py:161`` wraps it in a
     CALL COUNTER and asserts the count is ZERO for a pass-through
     traversal -- the green-but-vacuous shape exactly (a bypassed patch also
     counts zero), which is why the recipe classes a coincidence-satisfied
     assertion as ACTIVE. ``_library_media_viewer_state_cached`` excluded.
   - ``_sync_library_canvas`` -> **LATENT, kept** (33 sites across 10 files;
     "site" per the ingest controller's own definition -- one match, one
     line, of the 3-shape pattern set, deduplicated by line number within a
     file). Four movers forward bare ``self`` into this dispatcher
     (``handle_library_media_select_all``, ``...select_clear``, ``...sort``,
     ``...sort_choice``). Every one of the 33 sites was mapped to its
     ENCLOSING test function and compared against every function in the same
     file that names one of those four movers or presses one of their
     selectors: **zero overlap, in all ten files**. Same systemic shape and
     same verdict every sibling controller already carries.
   - ``_ANALYZE_ORIGIN_MEDIA``, ``_ANALYZE_ORIGIN_IMPORT``,
     ``LIBRARY_ROW_BROWSE_NOTES``/``_PROMPTS``/``_SKILLS``,
     ``LIBRARY_NOTES_SOURCE_DATABASE``, ``set_mode`` -> **LATENT**: plain
     module-attribute READS (a test asserting a constant or computing an
     expected value), never a patch.
   - ``asyncio`` -> **LATENT**: the one hit patches an attribute OF the
     shared ``asyncio`` module object, which is the same object in every
     importer, not a rebinding in ``library_screen``'s own globals.

5. **2 class-monkeypatch exclusions** (recipe §3's opening rule: a name a
   test patches on ``LibraryScreen`` keeps its whole call graph screen-routed until
   cleanup). ``_refresh_library_media_detail`` (``monkeypatch.setattr(LibraryScreen,
   ...)`` in ``test_library_entry_compose_once.py:779`` and
   ``test_library_shell.py:9416``) and ``_sync_library_media_reader_layout_from_shell``
   (``patch.object(type(screen), ...)`` in
   ``test_library_reader_press_scope_t22228.py:135``/``:177``). Both have mover callers,
   so both stay.

6. **1 shared-shell-helper exclusion, by the >=2-subsystems rule applied to
   a METHOD rather than a field.** ``_sanitize_media_field`` is media-NAMED
   but is called by ``_run_library_prompts_import`` (Prompts) and
   ``_library_note_keywords_from_input`` (Notes), and
   ``library_prompts_controller.py`` already binds it as one of ITS OWN
   general shell helpers (``test_library_prompts_wiring.py:511`` pins that).
   It stays on the screen; this controller binds it the same way.

7. **1 generic-dispatcher exclusion.** ``_toggle_library_media_reader_pane``
   is media-named but is the multi-subsystem reader-pane dispatcher that
   reads FOUR state objects -- the wave-6-verified ruling, restated by task
   1's own forward note. Stays screen-resident.

8. **2 bypassed-construction-lifecycle exclusions -- a NINTH bypass shape,
   found by this task's OWN battery rather than by any of its censuses.**
   ``_stop_library_media_selection_debounce`` and ``_stop_library_media_filter_timer``
   are called by ``on_screen_suspend``, a SCREEN-RESIDENT lifecycle hook, and
   ``Tests/UI/test_library_screen_reuse.py::test_on_screen_suspend_stops_
   every_timer_in_isolation`` invokes that hook directly on an
   ``object.__new__(LibraryScreen)`` instance -- ``__init__`` never ran, so
   ``self._media_controller`` does not exist and the delegator raises ``AttributeError:
   'LibraryScreen' object has no attribute '_media_controller'``. This is the
   CONTROLLER-PR analogue of recipe §3's seventh shape (which bites a STATE PR through
   the generated property shim): same bypassed-construction cause, different attribute,
   and equally undeferrable -- it goes red at the move commit itself, so the
   no-red-ships rule fixes it here rather than at cleanup. Unlike the state PR's version
   there is no cheap one-line fixture seed available, because seeding a controller means
   constructing one with 80+ keyword arguments; the accommodation is therefore the
   ordinary one, exclusion. Task 1's own forward note had already flagged both names as
   exclusion candidates for exactly this call path, which is the reason to read a
   predecessor's forward notes as hypotheses to TEST rather than as either facts or
   noise. The census that generalises: for every mover, ask whether a SCREEN-RESIDENT
   method calls it AND is invoked on a bypassed screen. This task ran it empirically --
   all 9 files in the repo containing
   ``object.__new__(LibraryScreen)``/``LibraryScreen.__new__``, run together after the
   two exclusions: **1 failed / 426 passed**, the one failure being
   ``test_library_ingest_retry_last.py::test_registry_ticks_only_reflow_
   footer_when_retry_availability_changes``, documented pre-existing in recipe §7 since
   wave-5 task 3. ``_stop_library_media_filter_timer`` has three MOVER callers and so
   also becomes a named late-binding dependency below;
   ``_stop_library_media_selection_debounce`` has none.
9. **3 screen-identity exclusions in a FOURTH form -- recipe §3's sixth
   bypass shape, as a MEMBERSHIP test rather than an ``is`` comparison.**
   ``_commit_library_media_return``, ``_library_media_focus_target_matches_ receipt``
   and ``_resolve_library_media_settlement_target`` each spell ``self in
   <widget>.ancestors`` / ``self not in <widget>.ancestors``. ``Widget.ancestors`` is
   the DOM parent chain up to the screen, so a moved body's ``self`` -- the CONTROLLER
   -- is never a member: the guard flips to permanently False (or permanently True for
   the negated form) and silently changes behaviour, exactly like Forms A/B/C. No
   accommodation exists; identity cannot be satisfied by a proxy.

   **How it was found, and the census gap it exposes.** The recipe's own
   sixth-shape census, as written, looks for ``... is self`` / ``... is not
   self`` (an ``ast.Compare`` whose operator is ``Is``/``IsNot``) and for
   bare ``self`` passed as a call ARGUMENT. This shape is neither: it is an
   ``ast.Compare`` with an ``In``/``NotIn`` operator, and a first pass of
   that census over all 251 candidates returned **zero** identity hits. The
   move shipped into this task's own battery and **19 of 163 tests failed in
   the return-settlement cluster against a 2-of-163 isolated baseline** --
   17 branch-unique, the signature assertion being ``assert
   'layout-settlement-failed' == 'exact-settled'``. **The standing
   correction: census bare ``self`` as an operand of ANY comparison
   operator, not just ``Is``/``IsNot`` -- and, stronger and cheaper, census
   EVERY bare ``self`` ``ast.Name`` in a moved body that is not the receiver
   of an attribute access.** That stronger form is exhaustive by
   construction. Run at the moment of the finding -- over the then-current
   mover set, the three ``ancestors`` methods still in it -- it returned 10
   occurrences: 3 ``getattr(self, "<literal>")`` reads, 4
   ``_sync_library_canvas(self, ...)`` duck-typed forwards, and the 3
   ``ancestors`` membership tests it exists to catch. Re-run over the FINAL
   140 movers, with those 3 excluded, it returns **7** -- the 3 ``getattr``
   reads and the 4 canvas forwards, every one of them bound. Both figures
   are stated because only the pair shows the census working: 10 is what it
   found, 7 is what survives.

   **The shape is more common than one incident suggests: there are FOUR ``self in/not
   in <widget>.ancestors`` sites in the 251-candidate cluster, not three.** The fourth
   is ``_library_media_settlement_tree`` (``library_screen.py:5872`` at this commit,
   ``:5646`` at the parent ``3dd7a745a``), which is already excluded under class 2 above
   and is therefore not reclassified -- but it means a subsystem can carry this shape in
   a method whose exclusion happens to be over-determined, and a census that stops at
   the methods it had to newly exclude will undercount how widespread the shape is.

10. **1 callback-identity exclusion -- a TENTH bypass shape, also found by
   this task's own battery.** ``_exit_library_media_viewer``'s body schedules its
   continuation as ``self.call_next(self._apply_library_media_list_ return, None)``, and
   ``test_screen_navigation.py:3109`` asserts ``continuation ==
   screen._apply_library_media_list_return`` on a REAL screen. Moved, ``self`` is the
   controller, so the captured callback is the CONTROLLER's bound method and the
   equality fails -- and note that excluding the CALLEE would not have fixed it either:
   the controller's late-binding property returns the injected ``lambda``, which is a
   third object again. The CALLER is what has to stay, so that ``self.<name>`` resolves
   to a screen-bound method whose ``__self__``/``__func__`` match the assertion's own.
   The census: any test comparing a captured callback against
   ``<receiver>.<cluster-name>`` as a BARE attribute (not a call, not an assignment
   target). Run over all 251 candidates across ``Tests/`` it returns 10 names, 9 of them
   already excluded on other grounds and 1 (``_navigate_to_media``) where the receiver
   holds a ``MagicMock`` set on the instance, which a delegator cannot disturb.

**140 of the 251 candidates move onto this controller** (48 ``@on`` handlers
+ 5 ``action_*`` + 3 ``@staticmethod`` + 84 plain).

**Byte-for-byte canon** (moved bodies never edited -- every name they
reference that is not this controller's own state is rebound under the SAME
name, per the two binding kinds; see ``LibraryPromptsController.__init__``
and ``ConsoleDictationController.__init__`` for the sibling worked
examples). The binding surface was derived MECHANICALLY, by walking all 140
moved bodies for every ``self.<attr>`` load/store AND every
``getattr(self, "<literal>")`` call, then subtracting this controller's own
state fields and the movers themselves -- **90 names** -- and then adding
**2 more the walk cannot see**, for **92**, every one pinned in
``test_media_controller_binds_every_name_its_moved_bodies_use``. That pin
holds **86** since TASK-36952.3.8 (measured: 18 framework services, the 25
state accessors of groups (b)/(b')/(c) and 43 group-(a) helpers; group (e)
is empty):

1. **Framework services** (``app``, ``app_instance``, ``call_after_refresh``,
   ``call_next``, ``check_action``, ``focused``, ``is_attached``,
   ``is_mounted``, ``is_running``, ``notify``, ``post_message``, ``query``,
   ``query_one``, ``refresh``, ``run_worker``, ``set_focus``, ``set_timer``,
   ``size``; 18: ``notify`` added by TASK-36952.3.1, ``check_action`` by
   TASK-36952.3.3 and ``is_attached`` by TASK-36952.3.6) are live-read from the screen via
   ``@property`` on every access -- never snapshotted. ``focused`` is here
   for the reason the skills series established: six movers reach it, and an
   unbound ``getattr(self, "focused", None)`` returns its default silently,
   forever.
2. **Everything else** is a NAMED dependency: (a) 43 general
   Library-wide shell helpers a moved body calls with explicit arguments (24
   at wave 7; TASK-36952.3.1 added five, TASK-36952.3.3 four,
   TASK-36952.3.5 one, TASK-36952.3.6 two, TASK-36952.3.7 five,
   TASK-36952.3.8 two), constructor callbacks until TASK-41757 made them the
   host's four service protocols --
   including the five review-set entry points the One Home Rule kept on the
   screen (``_active_review_set_banner``, ``_review_dismiss_receipt_name``,
   ``_review_selected_worker``, ``_review_set_picker_worker``,
   ``_review_these_worker``, ``_walk_active_review_set``); (b) 16 shared
   shell state accessors this cluster READS and never writes (TASK-36952.3.8
   added ``_library_stage_pick_landing``); (b') **7 it
   also WRITES** (``_library_selected_row_id``,
   ``_library_notes_programmatic_focus_target``,
   ``_library_notes_restoring_focus``, ``_library_list_entry_focus_timer``,
   ``_library_canvas_resync_pending``, since TASK-36952.3.6
   ``_library_entry_reconcile_dirty`` and since TASK-36952.3.7
   ``_review_dismiss_undo_in_flight``) -- getter **and** setter, a shape the
   prompts series did not need (its census found zero stores to a
   non-own-state name) and this one does; (c) 2 wiring accessors for the
   prior-extracted media controller instances task 1 kept off
   ``LibraryMediaState`` (``_library_media_browse_controller``,
   ``_library_media_trash_browse_controller`` -- 11 movers each, the
   cluster's most-referenced names); (e) none left: these were the named
   late-binding callables for the exclusions above that a MOVER called
   internally, each a ``lambda`` re-reading ``screen.<name>`` on every
   invocation, at CALL time, which is exactly why every bypass fixture
   named above kept working unmodified after the wave-7 move. There were
   44; TASK-36952.3.1 moved seven of their bodies here, TASK-36952.3.2 two
   more, TASK-36952.3.3 seven more, TASK-36952.3.4 six more,
   TASK-36952.3.5 two more, TASK-36952.3.6 eight more and TASK-36952.3.7
   eleven more, and TASK-36952.3.8 moved the last, ``_sanitize_media_field``,
   here as a staticmethod.

**The two bindings a ``self.<attr>`` walk cannot produce, and the precedent
that already knew about them.** ``_library_canvas_projection_depth`` and
``_library_canvas_resync_pending`` appear in NO moved body. They are read and
written by the SHARED ``_sync_library_canvas`` dispatcher, off the bare
``self`` those four movers hand it -- so on the controller they resolve
against the CONTROLLER, not the screen. The first is read as
``getattr(screen, "_library_canvas_projection_depth", 0)``: unbound, it
returns 0 forever, permanently disabling the projection-replay branch with no
exception and no red test anywhere in the standard battery -- the skills
series' ``focused`` shape, one indirection further out. This wave's own
mechanical binding census does NOT produce either name, and would have shipped
without them; what caught it was tracing the dispatcher's own body for the
media ``kind``. **The conversations exemplar had already found the identical
pair and bound it** (``library_conversations_controller.py``'s own module
docstring, group (c)/(d), and its
``_library_canvas_projection_depth``/``_library_canvas_resync_pending``
properties) -- so the finding here is a re-derivation, and the standing
lesson is the one that precedent implies: **any controller whose movers
forward bare ``self`` into ``_sync_library_canvas`` must read that
dispatcher's own body for its ``kind``, because the recipe's ``self.<attr>``
census over the moved bodies structurally cannot see it.** The full media path
of ``_sync_library_canvas`` needs 15
names off the object it is handed; the other 13 are covered (``query_one``,
``refresh``, ``call_after_refresh``, ``app``, ``is_running`` as framework
services; ``_selected_media_id`` through the state shim loop;
``_build_library_media_state``, ``_library_media_canvas_presentation``,
``_capture_library_media_focus_identity``, ``_restore_library_media_focus``,
``_library_media_trash_canvas_presentation`` as movers;
``_build_library_media_trash_state`` and
``_sync_library_skills_reader_layout_from_shell`` as named dependencies).

**Four class-level constants relocated, not duplicated.** ``_MEDIA_VIEW_LIST``,
``_MEDIA_VIEW_VIEWER``, ``_ANALYZE_ORIGIN_MEDIA`` and ``_ANALYZE_ORIGIN_IMPORT``
were module-level assignments in ``library_screen.py`` that moved bodies read
as bare globals. They move verbatim (comments included) to
``screen_constants.py`` -- the established home, the ingest series'
dead-zone-constant precedent -- and ``library_screen.py`` imports them back,
so ``library_screen_module._ANALYZE_ORIGIN_MEDIA``/``_ANALYZE_ORIGIN_IMPORT``
still resolve for ``test_library_ingest_analyze_skipped.py:611``/``:612``,
the two assertions task 1's forward note flagged. Re-spelling ``"media"`` in
a second file would have broken the single-source guarantee those constants
exist to provide.

**Construction order and import shape.** ``LibraryScreen.__init__`` builds
``self._media_controller`` right after ``self._prompts_controller``, matching
every other controller in that file, and the controller class is imported
**function-locally**, inside ``__init__``'s established lazy-import block --
never at module level. That is a hard constraint of this wave, not a style
preference: ``library_screen.py`` is deliberately absent from the
``_ui_ready`` boot-budget snapshot
(``Tests/Performance/boot_budget_snapshots/ui_ready_modules.txt``), and both
``Tests/Packaging/test_library_preimport_closure.py`` and
``Tests/Performance/test_ui_ready_module_census.py`` enforce it.

This subsystem's OWN state (every flat media field name the moved bodies
reference -- all 82, across TWO prefix families, resolved by task 1's
single-source ``media_state_shim_attr()``) is exposed through a generated
property loop reading ``self._media_state_accessor().<field>`` -- the same
generator shape task 1 installed on ``LibraryScreen`` (task 3 deleted that
screen block once this controller's own copy made it dead).

**TASK-36952.3.1 (2026-11-15), slice 1 of 8 of the remaining body move.**
19 more bodies moved here, byte-for-byte with their decorators: the Reader's
Find bar, the Escape label and viewer-back ladder, and the Console handoff
with its link Undo. The one token edit (coordinator ruling R2) drops
``handle_library_media_link_undo``'s ``self._media_controller.`` hop, since
``self`` is this controller now. Their seven group-(e) callbacks are gone;
five shell helpers and the ``notify`` framework service are bound instead.
``LibraryScreen`` keeps a delegator for 11 of the 19.

**TASK-36952.3.2 (2026-11-15), slice 2 of 8.** 24 more bodies moved here,
byte-for-byte with their decorators and no token edit: the ADR-055 mutation
interlock (claim, begin, complete, summary), bulk delete with its Undo,
Cancel and receipt, the single-item delete, the selection export, and the
edit save. Their two group-(e) callbacks are gone, and the screen's
``_local_source_counts`` is bound as a getter instead. ``LibraryScreen``
keeps a delegator for 17 of the 24. The one-claim-site guard
(``test_every_media_mutation_claims_the_interlock_at_one_audited_seam``)
now counts the screen module's source plus this one's, so no prose here may
spell the flag-claim assignment or the worker-group keyword literally: its
whitespace-tolerant regex counts docstrings too, and item 3 above did spell
the claim twice until this slice reworded it.

**TASK-36952.3.3 (2026-11-15), slice 3 of 8.** 23 more bodies moved here,
byte-for-byte with their decorators and no token edit: select mode and its
Space toggle, the row press, the browse request and the browse sync, the
type filter and its empty-page recoveries, the two debounce stops, and the
Reader's take-note action. Their seven callbacks are gone (six group (e),
plus the unpinned ``_library_media_list_unselectable``). Bound instead: the
``check_action`` framework service, ``_notes_controller`` and
``_notes_state`` getters (the take-note body creates the note through the
Notes controller and sets the Notes status line), and four shell helpers
(``_arm_stage_pick_landing``, ``_cancel_pending_review_set_resume``,
``_focus_library_list_entry_if_current``, ``_select_library_rail_row``).
``LibraryScreen`` keeps a delegator for 16 of the 23. Two wave-7 exclusion
classes above no longer hold for these names: the ``handle_library_media_row``
source census (class 3) now reads this class, and the bypassed-construction
suspend test (class 8) seeds a duck-typed ``_media_controller`` whose two
stop methods are these bodies bound to the screen's own ``_media_state``.

**TASK-36952.3.4 (2026-11-15), slice 4 of 8.** 19 more bodies moved here,
byte-for-byte with their decorators: the Trash view's state build and sync,
its focus fallbacks and action gates, Trash open, row press and Back, the
``r``/``x`` accelerators, and the permanent delete and restore with their
workers. The four token edits (ruling R2b) are the bodies' four
``LibraryScreen.<static>(...)`` calls, which now name this class: ``LibraryScreen``
is only a type-checking name in this module. Their six group-(e) callbacks
are gone, and nothing new is bound. The two Trash failure copies they read
moved to ``screen_constants.py``. ``LibraryScreen`` keeps a delegator for 11
of the 19. ``_build_library_media_trash_state`` is now a mover, so the
dispatcher's media-trash path above resolves both its state builder and its
presentation on this class, and the wave-7 class-2 exclusion of
``_sync_library_media_trash_state`` no longer holds: its one real-screen
patch now patches this controller.

**TASK-36952.3.5 (2026-11-15), slice 5 of 8.** 17 more bodies moved here,
byte-for-byte with their decorators and no token edit: the Reader's analysis
provider gate, Generate, dispatch and save with its row re-projection, and
the bulk Analyze run with its Select-mode and receipt actions. Their two
group-(e) callbacks are gone, and the screen's
``_update_library_ingest_dynamic_regions`` is bound as a shell helper instead
(the run's ``finally`` repaints the Import queue). The three bulk-Analyze
constants they read moved to ``screen_constants.py``. ``LibraryScreen`` keeps
a delegator for 8 of the 17. Two wave-7 exclusion classes above no longer
hold for these names: class 4's module-globals collisions
(``chat_api_call``, ``analysis_unavailable_reason``,
``resolve_ingest_analysis_provider``), whose test patches now target this
module, and class 2's instance patches of ``_analyze_one_library_media_item``,
``_library_media_unanalyzed_ids``, ``_notify_library_media_analysis_warning``
and ``_start_library_media_analyze``, which now patch this controller.

**TASK-36952.3.6 (2026-11-15), slice 6 of 8.** 16 more bodies moved here,
byte-for-byte with their decorator and no token edit: the Reader's detail
load with its reading-progress fetch and cache, the progress capture,
coalesced write queue and restore, the memoised viewer state and match
finder, the speaker-rename facts and handler, and the browse rows' review
decoration. Their eight group-(e) callbacks are gone. Bound instead: the
``is_attached`` framework service, the ``_library_snapshot_state_generation``
getter, the ``_library_entry_reconcile_dirty`` getter and setter, and two
shell helpers (``_review_set_service``,
``_schedule_library_entry_reconcile``). The two screen attributes only these
bodies used are now ``LibraryMediaState`` fields read through the shim loop
(``_library_media_rename_cache``; ``_review_done_map_cache``, a
bare-underscore name), and the restore budget they read moved to
``screen_constants.py``. ``LibraryScreen`` keeps a delegator for 8 of the
16. Three wave-7 exclusion classes no longer hold for these names: class 1's
unbound fake calls, which now name this class; class 4's
``build_library_media_viewer_state`` collision (and the
``find_content_matches`` wrap the literal census missed), whose test
wrappers now target this module; and class 5's ``_refresh_library_media_detail``
class patches, which now patch this class.

**TASK-36952.3.7 (2026-11-17), slice 7 of 8.** 23 more bodies moved here,
byte-for-byte with their decorators: the return-settlement machinery (the
settlement tree, return candidate, focus-target guard, arm, target resolve
and commit, stage reconcile and the two signatures), the adaptive reader
layout sync with its grip focus and open-time width restore, the stage's
"‹ Library" rail return, the empty-list focus fallback, the rail-switch
Reader keep, the surfaces-or-recompose seam, and the review-set exit,
toggle, Undo and receipt-close actions. The four token edits (ruling R2(a))
are the class-9 membership checks above: each ``self in``/``self not in
<widget>.ancestors`` now tests ``self._screen``, because this controller is
never a DOM ancestor and the check would otherwise be silently False (or,
negated, True) forever. Their eleven group-(e) callbacks are gone. Bound
instead, none of them a media-named screen method: five shell helpers
(``_library_adaptive_reader_allocation_is_current``,
``action_library_narrow_stage_return``, ``_notify_review_set``,
``_review_dismiss_undo_worker``, ``_toggle_reviewed_unguarded``) and the
``_review_dismiss_undo_in_flight`` getter and setter (the screen's Undo
worker clears that flag too, so it stays screen state). ``LibraryScreen``
keeps a delegator for 17 of the 23. Four wave-7 exclusion classes no longer
hold for these names: class 1's unbound fake calls (the review-set actions,
the return candidate), which now name this class; class 2's instance
patches of ``_arm_library_media_return_settlement``,
``_focus_library_media_grip_if_current``,
``_library_media_content_signature``, ``_library_media_layout_signature``,
``_library_media_settlement_tree`` and
``_reconcile_library_media_stage_presentation``, which now patch this
controller; class 5's ``_sync_library_media_reader_layout_from_shell``
class patches, which now patch this class; and class 9, which the R2(a)
tokens resolve.

**TASK-36952.3.8 (2026-11-17), slice 8 of 8: the cleanup.** Ruling R3:
``_sanitize_media_field`` (wave-7 class 6) moved here byte-for-byte as a
``@staticmethod``, so its group-(e) callable is gone and group (e) is empty.
``LibraryScreen`` keeps a static delegator at the old name, because it
imports this module lazily: the Prompts, Skills and Notes clusters' bindings
to the screen name are unchanged. The slice also pruned 40 screen
delegators that the earlier slices left with no caller through the screen
(``_MEDIA_CLUSTER_SCREEN_DELEGATOR_PRUNED``), the two dead Trash statics
among them: 30 in its second code commit, 8 more in its first fix round
and 2 more in its second. ``_toggle_library_media_reader_pane`` (class 7)
stays on the screen: it is the parent task's one AC #1 exception, the
multi-subsystem reader-pane dispatcher.

Ruling R4 (the parent's AC #2): the constructor takes a ``LibraryMediaHost``
(the Protocol above this class) instead of ``LibraryScreen``, and this
module no longer imports ``LibraryScreen``, even for type checking. Every
read through the host was then one of the Protocol's framework services
(TASK-41757 added the four shell-service protocols below). The
direct screen reaches became named dependencies: ``_library_media_unfiltered_total``'s
four shell-state reads go through the ``_library_source_total`` shell
helper; the TASK-38981 stage-pick landing reads the
``_library_stage_pick_landing`` getter and calls the ``_land_stage_pick``
helper; and TASK-40293's emptied-page landing calls this controller's own
``_library_media_empty_list_fallback_target`` rather than the screen's
delegator for it. The three per-field Notes getters (``_library_notes_compact``,
``_library_notes_focus_intent_generation``, ``_library_notes_source``) now
read the bound ``_notes_state``. No constructor argument calls a
media-named screen method; the remaining shell, review-set, Notes and
workspace callbacks are not media behaviour.

**TASK-41757 (2026-11-22): the shell callbacks became host protocols.**
Owner ruling 2026-11-22: "The screen implements protocols." The 43
group-(a) callbacks left the constructor. ``LibraryMediaHost`` now extends
four typed protocols (``LibraryShellServices``, ``LibraryReviewSetServices``,
``LibraryReaderLayoutSync``, ``LibraryWorkspaceDepthServices``) whose public
members ``LibraryScreen`` implements, and each group-(a) property returns
the host's member under the private name the moved bodies spell. No
constructor argument calls a screen method any more; the remaining ones are
single-field accessors and setters. Every read through the host is a
framework service or a member of those protocols. The screen's public names
resolve its private methods on each access, so a test's patch of the private
name reaches this controller too; a callback taken before the patch keeps
the method it took.
"""
from __future__ import annotations

import asyncio
import dataclasses
import threading
import time
import webbrowser
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, Protocol

from loguru import logger
from textual import on
from textual.containers import Vertical
from textual.css.query import NoMatches, QueryError
from textual.widget import Widget
from textual.widgets import Button, Input, OptionList, TextArea

from ...Chat.Chat_Functions import chat_api_call, extract_response_content
from ...Chat.chat_handoff_models import ChatHandoffPayload
from ...Library.ingest_analysis import (
    analysis_unavailable_reason,
    resolve_ingest_analysis_provider,
)
from ...Library.library_export_scope import ExportScope
from ...Library.library_media_reader_state import (
    MEDIA_FILTER_DEBOUNCE_SECONDS,
    SELECTION_SETTLE_SECONDS,
    LibraryMediaReaderSessionState,
    MediaReaderEffectiveLayout,
    begin_selection,
    enter_external_detail,
    leave_external_detail,
    reader_action_target,
    resolve_media_reader_layout,
    set_mode,
    set_more_open,
    settle_failure,
    settle_success,
)
from ...Library.library_media_state import (
    LIBRARY_MEDIA_REPORT_NAMES,
    MEDIA_SORT_CHOICES,
    LibraryMediaCanvasState,
    LibraryMediaTrashState,
    MediaBrowseScope,
    MediaTrashBrowseState,
    MediaTrashScope,
    build_library_media_browse_state,
    build_library_media_state,
    build_library_media_trash_state,
    library_media_delete_failed_notice,
    library_media_report_names,
    library_media_unresolved_notice,
    # (wave-7 round-2 merge) the review-selected path (since TASK-34000.32,
    # the basket resolve) reads this as a BARE module global, so it resolves
    # against THIS module's `__globals__` -- recipe SS3's module-globals-
    # coupling shape. It must be imported here, not reached through the screen.
    library_media_int_backing_id,
)
from ...Library.library_media_viewer_state import (
    MEDIA_EDIT_FORM_FIELDS,
    MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
    MEDIA_ORIGINAL_REVEAL_PATH_KEY,
    analysis_find_unavailable_reason,
    build_library_media_highlight_rows,
    build_library_media_viewer_state,
    detail_analysis_text,
    find_content_matches,
    media_analysis_dirty,
    media_edit_form_dirty,
    media_original_action,
    media_original_file_candidates,
    media_original_url_refusal,
)
from ...Library.library_shell_state import (
    LIBRARY_MEDIA_ANALYSIS_ALREADY_SAVING_COPY,
    LIBRARY_MEDIA_CHANGE_IN_PROGRESS_COPY,
    LIBRARY_ROW_BROWSE_CONVERSATIONS,
    LIBRARY_ROW_BROWSE_MEDIA,
    LIBRARY_ROW_BROWSE_NOTES,
    LIBRARY_ROW_BROWSE_PROMPTS,
    LIBRARY_ROW_BROWSE_SKILLS,
    LIBRARY_ROW_CREATE_NOTE,
    LIBRARY_ROW_CREATE_PROMPT,
    LIBRARY_ROW_CREATE_SKILL,
    LIBRARY_ROW_INGEST_MEDIA,
    library_disabled_action_label,
)
from ...Library.meeting_speaker_rename import (
    _meeting_speaker_legend_rows,
    can_rename_meeting_speakers,
)
from ...Utils.adaptive_reader_state import list_holds_the_stage
from ...Utils.input_validation import sanitize_string, validate_text_input
from ...Utils.library_rail_width import ordinary_emergency_required
from ...Widgets.Library import (
    LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
    LIBRARY_BROWSE_READER_SHELL_ID,
    LibraryMediaCanvas,
    LibraryBrowseReaderShell,
    LibraryMediaTrashCanvas,
    LibraryMediaViewer,
    MediaShellResized,
)
from ...Widgets.Library.library_media_canvas import (
    LibraryMediaRowGeometry,
    LibraryMediaRowGeometryChanged,
    LibraryMediaRowScroll,
)
from ...Widgets.Library.library_media_content import LibraryMediaContentBody
from ...Widgets.glyph_fallback import ascii_glyph_mode
from ...Workspaces.link_on_use import (
    UnlinkOutcome,
    decide_link_on_use,
    registry_unavailable_copy,
    unlink_item_from_workspace,
)
from .canvas_sync import (
    _adjacent_library_list_row,
    _apply_library_row_toggle,
    _sync_library_canvas,
)
from .library_media_browse_controller import _retry_failure_reason
from .library_media_trash_browse_controller import MediaTrashMutationClaim
from .library_media_state import (
    LibraryMediaFormFocusTarget,
    LibraryMediaLinkReceipt,
    LibraryMediaState,
    clear_closed_chooser_focus,
    media_state_shim_attr,
)
from .screen_constants import (
    _ANALYZE_AUTO_SKIP_REASON,
    _ANALYZE_ITEM_FAILED_REASON,
    _ANALYZE_ORIGIN_IMPORT,
    _ANALYZE_ORIGIN_MEDIA,
    _ANALYZE_SELECTED_WORKER_GROUP,
    _MEDIA_PROGRESS_RESTORE_LAYOUT_SIGNALS,
    _MEDIA_VIEW_LIST,
    _MEDIA_VIEW_VIEWER,
    _TRASH_PERMANENT_DELETE_FAILURE_COPY,
    _TRASH_RESTORE_FAILURE_COPY,
    LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY,
    LIBRARY_MEDIA_EDIT_DIRTY_VETO_COPY,
    LIBRARY_MEDIA_HANDOFF_EXCERPT_CHARS,
    LIBRARY_MEDIA_PREVIEW_CACHE_LIMIT,
    LIBRARY_NOTES_SOURCE_DATABASE,
    LIBRARY_PROMPT_DIRTY_ESCAPE_CHIP,
)
from .screen_support_types import (
    LibraryEntryReconcileResult,
    _LibraryMediaReturnReceipt,
    _LibraryMediaReturnSettlement,
    _LibraryMediaSettlementOutcome,
    _LibraryMediaSuccessfulFocusOwnership,
)

if TYPE_CHECKING:
    from ...Library.review_set_service import ReviewSetService
    from ...Utils.adaptive_reader_state import PaneName
    from ...Workspaces.display_state import LibraryWorkspaceDepthState


def _media_row_by_id(rows: Iterable[Widget], media_id: str) -> Widget | None:
    """Find the mounted row for a stable Media record."""
    for row in rows:
        if str(getattr(row, "media_id", "") or "") == media_id:
            return row
    return None


#: TASK-34000.32 (L-07): the field each Reader authoring form opens into.
_MEDIA_FORM_FIRST_FIELD: dict[str, str] = {
    "analysis": "#library-media-analysis-edit-text",
    "edit": "#library-media-edit-title",
}
#: ...and the container that holds each form (review I1, fix round 1).
_MEDIA_FORM_CONTAINER: dict[str, str] = {
    "analysis": "library-media-analysis-edit-form",
    "edit": "library-media-edit-form",
}
#: TASK-34000.32 (ADR-067 amendment point 4): a bulk Delete whose basket
#: read failed -- nothing left the selection, and nothing was deleted.
_BASKET_UNREADABLE_DELETE = "Couldn't check the selected items; nothing was deleted."
#: TASK-34000.32 L-22 fix round 1 (I-2): how long a Reader detail load waits
#: for the local-original probe (one ``stat``) before it shows the item
#: without a reveal action. A dead network mount can hang that ``stat``.
_MEDIA_ORIGINAL_PROBE_TIMEOUT_S = 1.0
#: Fix round 2 (N-1): original-file probes still running, by candidates.
_PENDING_ORIGINAL_PROBES: dict[tuple[str, ...], Future[tuple[str, str]]] = {}
_PENDING_ORIGINAL_PROBES_LOCK = threading.Lock()
_PENDING_ORIGINAL_REVEALS: set[str] = set()
_PENDING_ORIGINAL_REVEALS_LOCK = threading.Lock()


def _media_app_notify_fn(host: Any) -> Callable[..., Any] | None:
    try:
        app = host.app_instance
    except AttributeError:
        return None
    if app is None:
        return None
    try:
        notify = app.notify
    except AttributeError:
        return None
    return notify if callable(notify) else None


def _media_reading_scope_service(host: Any) -> Any:
    try:
        app = host.app_instance
    except AttributeError:
        return None
    if app is None:
        return None
    try:
        return app.media_reading_scope_service
    except AttributeError:
        return None


def _library_media_edit_fields_locked(host: Any) -> bool:
    state = host._media_state
    targets = getattr(state, "bulk_keyword_target_ids", frozenset())
    return bool(
        targets
        and getattr(state, "editing", False)
        and state.reader_session.loaded_id in targets
    )


def _clear_library_media_keyword_edit_lock(host: Any) -> None:
    host._media_state.bulk_keyword_target_ids = frozenset()
    setter = getattr(host, "_set_library_media_edit_fields_disabled", None)
    if callable(setter):
        setter(False)


def _probe_original_file(
    candidates: tuple[str, ...], resolve: Callable[[], tuple[str, str]]
) -> Future[tuple[str, str]]:
    """Run ``resolve`` on its own daemon thread, or join the one still running.

    TASK-34000.32 fix round 2 (N-1). A ``stat`` on a dead network mount can
    hang for minutes. On the shared default executor each hung probe held a
    worker -- about a dozen starve the app's other ``to_thread`` work -- and
    the executor joins its workers at exit, so one could hold quit. A daemon
    thread is abandoned at exit, and reopening an item whose probe still
    hangs waits on that same thread instead of starting another. The caller
    awaits ``asyncio.wrap_future`` of the result, which the loop receives
    through ``call_soon_threadsafe``.

    Args:
        candidates: The source's candidate paths: the probe's identity.
        resolve: The blocking probe.

    Returns:
        A future already marked running, so a waiter that times out cannot
        cancel it from under the next one; the thread resolves it.
    """
    with _PENDING_ORIGINAL_PROBES_LOCK:
        pending = _PENDING_ORIGINAL_PROBES.get(candidates)
        if pending is not None:
            return pending
        future: Future[tuple[str, str]] = Future()
        future.set_running_or_notify_cancel()
        _PENDING_ORIGINAL_PROBES[candidates] = future

    def run() -> None:
        try:
            future.set_result(resolve())
        except Exception as exc:  # the waiter fails closed on it
            future.set_exception(exc)
        finally:
            with _PENDING_ORIGINAL_PROBES_LOCK:
                _PENDING_ORIGINAL_PROBES.pop(candidates, None)

    thread = threading.Thread(target=run, name="library-original-probe", daemon=True)
    try:
        thread.start()
    except Exception as exc:
        # Fix round 3 (R2-1): no thread ("can't start new thread"). A left
        # entry would make every later open join a probe that never ends.
        with _PENDING_ORIGINAL_PROBES_LOCK:
            _PENDING_ORIGINAL_PROBES.pop(candidates, None)
        future.set_exception(exc)
        raise
    return future


# TASK-41757 (owner ruling 2026-11-22: "the screen implements protocols"):
# the Library shell services this controller calls, which it used to take as
# 43 constructor callbacks into LibraryScreen's private methods. LibraryScreen
# implements all four; LibraryMediaHost below extends them, so the host the
# controller already holds carries them.
class LibraryShellServices(Protocol):
    """Rail and list-entry focus, routing, surfaces and shared helpers."""

    def acknowledge_library_destination_change(self) -> None: ...
    def action_library_narrow_stage_return(self) -> None: ...
    async def apply_library_open_item_surface(
        self, build: Callable[[], Widget], *, then: Callable[[], None] | None = None
    ) -> None: ...
    def arm_library_list_entry_focus(
        self,
        *,
        media_return: _LibraryMediaReturnReceipt | None = None,
        empty_target: str = "#library-notes-filter",
    ) -> None: ...
    def arm_stage_pick_landing(self, destination: str, item_id: object) -> None: ...
    def close_open_library_choice_strip(self) -> bool: ...
    def disarm_library_list_entry_focus(self) -> None: ...
    def focus_library_control(self, selector: str) -> None: ...
    def focus_library_list_entry(self) -> None: ...
    def focus_library_list_entry_if_current(self, generation: int) -> None: ...
    def focus_library_rail_action(self, selector: str) -> None: ...
    def land_stage_pick(
        self, destination: str, item_id: object, shell_selector: str
    ) -> None: ...
    def library_adaptive_reader_allocation_is_current(self, reader: Widget) -> bool: ...
    def library_entry_route_key(self) -> tuple[object, ...]: ...
    def library_focus_is_held(self) -> bool: ...
    def library_open_choice_strip(self) -> tuple[str, str, str] | None: ...
    def library_source_total(self, source_type: str) -> int | None: ...
    async def open_library_export_canvas(self, scope: ExportScope) -> None: ...
    async def open_library_item_by_id(
        self,
        source_type: str,
        record_id: str,
        *,
        display_name: str = "",
        entry_origin: bool = False,
        required_database: Any | None = None,
        required_authority: str = "",
    ) -> LibraryEntryReconcileResult | None: ...
    def register_library_footer_shortcuts(self) -> None: ...
    def request_library_reader_layout_refresh(self, generation: int) -> None: ...
    @staticmethod
    async def run_library_service_call(
        callable_obj: Any, *args: Any, isolate_in_worker: bool = False, **kwargs: Any
    ) -> Any: ...
    @staticmethod
    def safe_text(value: Any, fallback: str = "", *, max_length: int = 500) -> str: ...
    def schedule_library_entry_reconcile(
        self, generation: int, route_key: tuple[object, ...]
    ) -> None: ...
    async def select_library_rail_row(self, row_id: str) -> None: ...
    @classmethod
    def source_record_id(cls, record: Mapping[str, Any]) -> str | None: ...
    def update_library_ingest_dynamic_regions(
        self, allow_structural_recompose: bool = True, allow_screen_fallback: bool = True
    ) -> None: ...


class LibraryReviewSetServices(Protocol):
    """The review-set entry points the One Home Rule keeps on the screen."""

    def active_review_set_banner(self) -> str | None: ...
    def cancel_pending_review_set_resume(self) -> None: ...
    def notify_review_set(
        self, message: str, *, severity: str = "information"
    ) -> None: ...
    def review_dismiss_receipt_name(self) -> str: ...
    async def review_dismiss_undo_worker(self, receipt: tuple[str, str, bool]) -> None: ...
    async def review_selected_worker(self, backing_ids: tuple[int, ...]) -> None: ...
    async def review_set_picker_worker(self) -> None: ...
    def review_set_service(self) -> ReviewSetService | None: ...
    async def review_these_worker(self) -> None: ...
    def toggle_reviewed_unguarded(self, service: ReviewSetService) -> None: ...
    def walk_active_review_set(self, direction: int) -> bool: ...


class LibraryReaderLayoutSync(Protocol):
    """The sibling routes' adaptive reader-layout syncs, run from the shell."""

    def sync_library_conversation_reader_layout_from_shell(
        self,
        priority: Literal["library", "items"] | None = None,
        *,
        manual_reopen: PaneName | None = None,
    ) -> None: ...
    def sync_library_notes_reader_layout_from_shell(
        self,
        priority: Literal["library", "items"] | None = None,
        *,
        manual_reopen: PaneName | None = None,
        ignore_previous: bool = False,
    ) -> None: ...
    def sync_library_prompts_reader_layout_from_shell(
        self, priority: Literal["library", "items"] | None = None
    ) -> None: ...
    def sync_library_skills_reader_layout_from_shell(
        self, priority: Literal["library", "items"] | None = None
    ) -> None: ...


class LibraryWorkspaceDepthServices(Protocol):
    """The shell's cached workspace-depth state."""

    def invalidate_library_workspace_depth_state(self) -> None: ...
    def library_workspace_depth_state(
        self, *, refresh: bool = False
    ) -> LibraryWorkspaceDepthState: ...


class LibraryMediaHost(
    LibraryShellServices,
    LibraryReviewSetServices,
    LibraryReaderLayoutSync,
    LibraryWorkspaceDepthServices,
    Protocol,
):
    """The DOM node this controller works through (coordinator ruling R4).

    ``LibraryScreen`` implements it. This controller owns no DOM of its own,
    so it reads the framework services below off the host, and calls the
    shell services of the four protocols it extends (TASK-41757); the shell
    state it needs arrives as named constructor accessors. The host's
    identity matters too: the four ``<widget>.ancestors`` membership checks
    (ruling R2(a)) test it.
    """

    @property
    def app(self) -> Any: ...

    @property
    def app_instance(self) -> Any: ...

    @property
    def call_after_refresh(self) -> Callable[..., Any]: ...

    @property
    def call_next(self) -> Callable[..., Any]: ...

    @property
    def check_action(self) -> Callable[..., Any]: ...

    @property
    def focus_chain(self) -> list[Widget]: ...

    @property
    def focused(self) -> Widget | None: ...

    @property
    def is_attached(self) -> bool: ...

    @property
    def is_mounted(self) -> bool: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def notify(self) -> Callable[..., Any]: ...

    @property
    def post_message(self) -> Callable[..., Any]: ...

    @property
    def query(self) -> Callable[..., Any]: ...

    @property
    def query_one(self) -> Callable[..., Any]: ...

    @property
    def refresh(self) -> Callable[..., Any]: ...

    @property
    def run_worker(self) -> Callable[..., Any]: ...

    @property
    def set_focus(self) -> Callable[..., Any]: ...

    @property
    def set_timer(self) -> Callable[..., Any]: ...

    @property
    def size(self) -> Any: ...


class LibraryMediaController:
    """Owns the Library Media cluster (140 methods).

    Holds no state of its own beyond what it reads and writes through
    ``LibraryMediaState`` (via the injected accessor) and the shared
    shell/framework/wiring bindings below. ``LibraryScreen`` constructs
    exactly one of these, in ``__init__`` right after
    ``self._prompts_controller``, and keeps a one-line delegator for 118 of
    the 140 original names this cluster moved -- task 3 (the cleanup PR,
    media series 3/3) pruned the 22 nothing external reaches.
    TASK-36952.3.1 moved 19 more here and kept a delegator for 11 of them;
    TASK-36952.3.2 moved 24 more and kept a delegator for 17;
    TASK-36952.3.3 moved 23 more and kept a delegator for 16;
    TASK-36952.3.4 moved 19 more and kept a delegator for 11;
    TASK-36952.3.5 moved 17 more and kept a delegator for 8;
    TASK-36952.3.6 moved 16 more and kept a delegator for 8;
    TASK-36952.3.7 moved 23 more and kept a delegator for 17.
    TASK-36952.3.8 moved ``_sanitize_media_field`` here behind a static
    screen delegator and pruned 40 delegators nothing reached.
    """

    def __init__(
        self,
        screen: LibraryMediaHost,
        *,
        media_state_accessor,
        # -- shared shell state this cluster READS (group (b), getter-only).
        library_canvas_projection_depth_accessor,
        library_compose_generation_accessor,
        library_list_entry_focus_deadline_accessor,
        library_list_entry_focus_generation_accessor,
        library_pending_list_entry_focus_accessor,
        library_pending_list_entry_focus_anchor_accessor,
        library_pending_list_entry_media_return_accessor,
        library_snapshot_state_generation_accessor,
        library_stage_pick_landing_accessor,
        local_source_counts_accessor,
        local_source_records_accessor,
        notes_controller_accessor,
        notes_state_accessor,
        # -- shared shell state this cluster also WRITES (group (b'),
        #    getter + setter; the mechanical binding census found exactly
        #    five such names; TASK-36952.3.6 added a sixth, TASK-36952.3.7 a
        #    seventh).
        library_canvas_resync_pending_accessor,
        set_library_canvas_resync_pending,
        library_entry_reconcile_dirty_accessor,
        set_library_entry_reconcile_dirty,
        library_list_entry_focus_timer_accessor,
        set_library_list_entry_focus_timer,
        library_notes_programmatic_focus_target_accessor,
        set_library_notes_programmatic_focus_target,
        library_notes_restoring_focus_accessor,
        set_library_notes_restoring_focus,
        library_selected_row_id_accessor,
        set_library_selected_row_id,
        review_dismiss_undo_in_flight_accessor,
        set_review_dismiss_undo_in_flight,
        # -- the 2 prior-extracted media WIRING controller instances task 1
        #    deliberately kept off `LibraryMediaState` (group (c)).
        library_media_browse_controller_accessor,
        library_media_trash_browse_controller_accessor,
    ) -> None:
        """Build the controller and bind everything its moved bodies need.

        Every moved method body below (wave 7's 140, then each TASK-36952.3
        slice's) is a byte-for-byte copy of the pre-extraction
        ``LibraryScreen`` method: no internal line was edited to retarget a
        call or an attribute, apart from the token edits the module
        docstring lists. That is possible because
        this constructor binds every name those bodies reference that is not
        this controller's own state, under the SAME name the original method
        used. See the module docstring for the binding kinds this follows and
        the full per-parameter derivation.

        Args:
            screen: The host, a ``LibraryMediaHost`` (``LibraryScreen``
                implements it; TASK-36952.3.8, coordinator ruling R4). Used
                only for the host's framework services (the eighteen
                properties below, plus ``focus_chain`` read directly), the
                43 shell services of the four protocols it extends, reached
                through the group-(a) properties below (TASK-41757), and,
                since TASK-36952.3.7, as the identity the four moved
                ``<widget>.ancestors`` membership checks test (ruling
                R2(a)) -- this cluster owns no DOM of its own.
            media_state_accessor: Returns the live ``LibraryMediaState``
                (``LibraryScreen._media_state``, task 1). Backs every
                generated flat media-field property below.
        """
        self._screen = screen
        self._media_state_accessor = media_state_accessor
        self._library_canvas_projection_depth_accessor = library_canvas_projection_depth_accessor
        self._library_compose_generation_accessor = library_compose_generation_accessor
        self._library_list_entry_focus_deadline_accessor = library_list_entry_focus_deadline_accessor
        self._library_list_entry_focus_generation_accessor = library_list_entry_focus_generation_accessor
        self._library_pending_list_entry_focus_accessor = library_pending_list_entry_focus_accessor
        self._library_pending_list_entry_focus_anchor_accessor = library_pending_list_entry_focus_anchor_accessor
        self._library_pending_list_entry_media_return_accessor = library_pending_list_entry_media_return_accessor
        self._library_snapshot_state_generation_accessor = library_snapshot_state_generation_accessor
        self._library_stage_pick_landing_accessor = library_stage_pick_landing_accessor
        self._local_source_counts_accessor = local_source_counts_accessor
        self._local_source_records_accessor = local_source_records_accessor
        self._notes_controller_accessor = notes_controller_accessor
        self._notes_state_accessor = notes_state_accessor
        self._library_canvas_resync_pending_accessor = library_canvas_resync_pending_accessor
        self._set_library_canvas_resync_pending_fn = set_library_canvas_resync_pending
        self._library_entry_reconcile_dirty_accessor = library_entry_reconcile_dirty_accessor
        self._set_library_entry_reconcile_dirty_fn = set_library_entry_reconcile_dirty
        self._library_list_entry_focus_timer_accessor = library_list_entry_focus_timer_accessor
        self._set_library_list_entry_focus_timer_fn = set_library_list_entry_focus_timer
        self._library_notes_programmatic_focus_target_accessor = library_notes_programmatic_focus_target_accessor
        self._set_library_notes_programmatic_focus_target_fn = set_library_notes_programmatic_focus_target
        self._library_notes_restoring_focus_accessor = library_notes_restoring_focus_accessor
        self._set_library_notes_restoring_focus_fn = set_library_notes_restoring_focus
        self._library_selected_row_id_accessor = library_selected_row_id_accessor
        self._set_library_selected_row_id_fn = set_library_selected_row_id
        self._review_dismiss_undo_in_flight_accessor = review_dismiss_undo_in_flight_accessor
        self._set_review_dismiss_undo_in_flight_fn = set_review_dismiss_undo_in_flight
        self._library_media_browse_controller_accessor = library_media_browse_controller_accessor
        self._library_media_trash_browse_controller_accessor = library_media_trash_browse_controller_accessor

    # -- framework services: live-read properties, never snapshotted ------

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
    def call_next(self) -> Any:
        return self._screen.call_next

    @property
    def check_action(self) -> Any:
        return self._screen.check_action

    @property
    def focused(self) -> Any:
        return self._screen.focused

    @property
    def is_attached(self) -> Any:
        return self._screen.is_attached

    @property
    def is_mounted(self) -> Any:
        return self._screen.is_mounted

    @property
    def is_running(self) -> Any:
        return self._screen.is_running

    @property
    def notify(self) -> Any:
        return self._screen.notify

    @property
    def post_message(self) -> Any:
        return self._screen.post_message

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
    def run_worker(self) -> Any:
        return self._screen.run_worker

    @property
    def set_focus(self) -> Any:
        return self._screen.set_focus

    @property
    def set_timer(self) -> Any:
        return self._screen.set_timer

    @property
    def size(self) -> Any:
        return self._screen.size


    # -- this cluster's OWN state, under the screen's own name -------------

    @property
    def _media_state(self) -> Any:
        """This cluster's OWN state object, under the screen's own name.

        (wave-8 close, a BEHAVIOUR FIX -- the wave's one deliberate behaviour
        change.) No moved body spells ``self._media_state``: every one of the
        140 of them reads a flat ``_library_media_<field>`` property from the
        generated shim loop at the bottom of this file, and that is how the
        byte-for-byte canon keeps them unedited. This accessor exists for the
        SHARED dispatchers in ``canvas_sync.py``, which are handed a bare
        ``self`` by this cluster's own methods and so have to resolve the
        media state on EITHER receiver: the screen
        (``LibraryScreen._media_state``) or this controller.

        Without it the wave-7 dotted retarget was only half done, and the
        missing half was live in production: ``_sync_library_canvas``'s media
        leg assigns through ``screen._media_state.selected_media_id``
        (``canvas_sync.py``), and ``handle_library_media_select_all`` /
        ``handle_library_media_select_clear`` below call
        ``_sync_library_canvas(self, "media")`` with a CONTROLLER ``self``, so
        every media "Select all"/"Clear" press raised ``AttributeError`` into
        that dispatcher's own ``except Exception`` and degraded into the
        whole-screen recompose the Tier-1 targeted-sync design exists to
        avoid -- with no exception surfaced and no red test. Found by the
        wave-8 notes cleanup's receiver census (the notes controller declares
        the same accessor for the same reason) and fixed here.

        Mutation-verified: removing this property reds
        ``test_media_row_toggle_resolves_the_dotted_state_path[controller]``
        and leaves the ``[screen]`` leg green; reverting ``canvas_sync.py``'s
        media branch to the computed flat name reds the ``[screen]`` leg and
        leaves ``[controller]`` green (the flat name still resolves through
        the shim loop below).
        """
        return self._media_state_accessor()


    # -- shared shell state, read-only (group (b)) -------------------------

    @property
    def _library_canvas_projection_depth(self) -> Any:
        return self._library_canvas_projection_depth_accessor()

    @property
    def _library_compose_generation(self) -> Any:
        return self._library_compose_generation_accessor()

    @property
    def _library_list_entry_focus_deadline(self) -> Any:
        return self._library_list_entry_focus_deadline_accessor()

    @property
    def _library_list_entry_focus_generation(self) -> Any:
        return self._library_list_entry_focus_generation_accessor()

    # TASK-36952.3.8: the three Notes fields read straight off the bound
    # Notes state object rather than through a getter each.
    @property
    def _library_notes_compact(self) -> Any:
        return self._notes_state.compact

    @property
    def _library_notes_focus_intent_generation(self) -> Any:
        return self._notes_state.focus_intent_generation

    @property
    def _library_notes_source(self) -> Any:
        return self._notes_state.source

    @property
    def _library_pending_list_entry_focus(self) -> Any:
        return self._library_pending_list_entry_focus_accessor()

    @property
    def _library_pending_list_entry_focus_anchor(self) -> Any:
        return self._library_pending_list_entry_focus_anchor_accessor()

    @property
    def _library_pending_list_entry_media_return(self) -> Any:
        return self._library_pending_list_entry_media_return_accessor()

    @property
    def _library_snapshot_state_generation(self) -> Any:
        return self._library_snapshot_state_generation_accessor()

    @property
    def _library_stage_pick_landing(self) -> Any:
        return self._library_stage_pick_landing_accessor()

    @property
    def _local_source_counts(self) -> Any:
        return self._local_source_counts_accessor()

    @property
    def _local_source_records(self) -> Any:
        return self._local_source_records_accessor()

    @property
    def _notes_controller(self) -> Any:
        return self._notes_controller_accessor()

    @property
    def _notes_state(self) -> Any:
        return self._notes_state_accessor()

    @property
    def _library_media_unfiltered_total(self) -> int | None:
        """The rail's whole-Media count, for the scope line's "N of M".

        task-32350. TASK-36952.3.8 moved the four shell-state reads behind
        the named ``library_source_total`` shell helper
        (``LibraryScreen._library_source_total``), so this controller no
        longer reaches into the screen for them.

        Returns:
            The Library's Media count, or ``None`` while the snapshot is
            not trustworthy -- the count's ``0`` default would otherwise
            render as "1 of 0".
        """
        return self._library_source_total("media")


    # -- shared shell state this cluster also writes (group (b')) ----------

    @property
    def _library_canvas_resync_pending(self) -> Any:
        return self._library_canvas_resync_pending_accessor()

    @_library_canvas_resync_pending.setter
    def _library_canvas_resync_pending(self, value: Any) -> None:
        self._set_library_canvas_resync_pending_fn(value)

    @property
    def _library_entry_reconcile_dirty(self) -> Any:
        return self._library_entry_reconcile_dirty_accessor()

    @_library_entry_reconcile_dirty.setter
    def _library_entry_reconcile_dirty(self, value: Any) -> None:
        self._set_library_entry_reconcile_dirty_fn(value)

    @property
    def _library_list_entry_focus_timer(self) -> Any:
        return self._library_list_entry_focus_timer_accessor()

    @_library_list_entry_focus_timer.setter
    def _library_list_entry_focus_timer(self, value: Any) -> None:
        self._set_library_list_entry_focus_timer_fn(value)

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
    def _review_dismiss_undo_in_flight(self) -> Any:
        return self._review_dismiss_undo_in_flight_accessor()

    @_review_dismiss_undo_in_flight.setter
    def _review_dismiss_undo_in_flight(self, value: Any) -> None:
        self._set_review_dismiss_undo_in_flight_fn(value)


    # -- prior-extracted media wiring controllers (group (c)) --------------

    @property
    def _library_media_browse_controller(self) -> Any:
        return self._library_media_browse_controller_accessor()

    @property
    def _library_media_trash_browse_controller(self) -> Any:
        return self._library_media_trash_browse_controller_accessor()


    # -- general Library-wide shell helpers (group (a)): the host's shell
    #    services (TASK-41757), under the private names the moved bodies spell.

    @property
    def _acknowledge_library_destination_change(self) -> Any:
        return self._screen.acknowledge_library_destination_change

    @property
    def action_library_narrow_stage_return(self) -> Any:
        return self._screen.action_library_narrow_stage_return

    @property
    def _active_review_set_banner(self) -> Any:
        return self._screen.active_review_set_banner

    @property
    def _apply_library_open_item_surface(self) -> Any:
        return self._screen.apply_library_open_item_surface

    @property
    def _arm_library_list_entry_focus(self) -> Any:
        return self._screen.arm_library_list_entry_focus

    @property
    def _arm_stage_pick_landing(self) -> Any:
        return self._screen.arm_stage_pick_landing

    @property
    def _cancel_pending_review_set_resume(self) -> Any:
        return self._screen.cancel_pending_review_set_resume

    @property
    def _close_open_library_choice_strip(self) -> Any:
        return self._screen.close_open_library_choice_strip

    @property
    def _disarm_library_list_entry_focus(self) -> Any:
        return self._screen.disarm_library_list_entry_focus

    @property
    def _focus_library_control(self) -> Any:
        return self._screen.focus_library_control

    @property
    def _focus_library_list_entry(self) -> Any:
        return self._screen.focus_library_list_entry

    @property
    def _focus_library_list_entry_if_current(self) -> Any:
        return self._screen.focus_library_list_entry_if_current

    @property
    def _focus_library_rail_action(self) -> Any:
        return self._screen.focus_library_rail_action

    @property
    def _invalidate_library_workspace_depth_state(self) -> Any:
        return self._screen.invalidate_library_workspace_depth_state

    @property
    def _land_stage_pick(self) -> Any:
        return self._screen.land_stage_pick

    @property
    def _library_adaptive_reader_allocation_is_current(self) -> Any:
        return self._screen.library_adaptive_reader_allocation_is_current

    @property
    def _library_entry_route_key(self) -> Any:
        return self._screen.library_entry_route_key

    @property
    def _library_focus_is_held(self) -> Any:
        return self._screen.library_focus_is_held

    @property
    def _library_open_choice_strip(self) -> Any:
        return self._screen.library_open_choice_strip

    @property
    def _library_source_total(self) -> Any:
        return self._screen.library_source_total

    @property
    def _library_workspace_depth_state(self) -> Any:
        return self._screen.library_workspace_depth_state

    @property
    def _notify_review_set(self) -> Any:
        return self._screen.notify_review_set

    @property
    def _open_library_export_canvas(self) -> Any:
        return self._screen.open_library_export_canvas

    @property
    def _open_library_item_by_id(self) -> Any:
        return self._screen.open_library_item_by_id

    @property
    def _register_footer_shortcuts(self) -> Any:
        return self._screen.register_library_footer_shortcuts

    @property
    def _review_dismiss_receipt_name(self) -> Any:
        return self._screen.review_dismiss_receipt_name

    @property
    def _review_dismiss_undo_worker(self) -> Any:
        return self._screen.review_dismiss_undo_worker

    @property
    def _review_selected_worker(self) -> Any:
        return self._screen.review_selected_worker

    @property
    def _review_set_picker_worker(self) -> Any:
        return self._screen.review_set_picker_worker

    @property
    def _review_set_service(self) -> Any:
        return self._screen.review_set_service

    @property
    def _review_these_worker(self) -> Any:
        return self._screen.review_these_worker

    @property
    def _run_library_service_call(self) -> Any:
        return self._screen.run_library_service_call

    @property
    def _safe_text(self) -> Any:
        return self._screen.safe_text

    @property
    def _schedule_library_entry_reconcile(self) -> Any:
        return self._screen.schedule_library_entry_reconcile

    @property
    def _select_library_rail_row(self) -> Any:
        return self._screen.select_library_rail_row

    @property
    def _source_record_id(self) -> Any:
        return self._screen.source_record_id

    @property
    def _sync_library_conversation_reader_layout_from_shell(self) -> Any:
        return self._screen.sync_library_conversation_reader_layout_from_shell

    @property
    def _sync_library_notes_reader_layout_from_shell(self) -> Any:
        return self._screen.sync_library_notes_reader_layout_from_shell

    @property
    def _sync_library_prompts_reader_layout_from_shell(self) -> Any:
        return self._screen.sync_library_prompts_reader_layout_from_shell

    @property
    def _sync_library_skills_reader_layout_from_shell(self) -> Any:
        return self._screen.sync_library_skills_reader_layout_from_shell

    @property
    def _toggle_reviewed_unguarded(self) -> Any:
        return self._screen.toggle_reviewed_unguarded

    @property
    def _update_library_ingest_dynamic_regions(self) -> Any:
        return self._screen.update_library_ingest_dynamic_regions

    @property
    def _walk_active_review_set(self) -> Any:
        return self._screen.walk_active_review_set

    @property
    def request_library_reader_layout_refresh(self) -> Any:
        return self._screen.request_library_reader_layout_refresh


    # -- moved cluster methods (140), byte-for-byte, original file order --
    def _project_library_media_stage_classes(self, shell_grid: Widget) -> bool:
        """Project effective Media stage classes; return whether they changed."""
        changed = False
        if shell_grid.has_class("library-notes-compact"):
            shell_grid.remove_class("library-notes-compact")
            changed = True
        if shell_grid.has_class("library-adaptive-compact") != self._library_notes_compact:
            shell_grid.set_class(
                self._library_notes_compact,
                "library-adaptive-compact",
            )
            changed = True
        if changed:
            current_owner: LibraryMediaRowScroll | None = None
            if shell_grid.is_attached:
                tree = self._library_media_settlement_tree()
                if tree is not None and shell_grid in tree[0].ancestors:
                    current_owner = tree[2]
            self._advance_library_media_presentation_epoch(current_owner)
        return changed

    def _adopt_library_media_row_owner(self, owner: LibraryMediaRowScroll) -> bool:
        """Advance presentation authority when the row owner is replaced."""
        owner_identity = id(owner)
        if self._library_media_current_owner is owner:
            return False
        self._library_media_current_owner = owner
        self._library_media_presentation_epoch += 1
        self._library_media_geometry_floor_owner_identity = owner_identity
        self._library_media_geometry_floor = 0
        self._library_media_return_settlement = None
        return True

    def _advance_library_media_presentation_epoch(
        self,
        owner: LibraryMediaRowScroll | None,
        *,
        rearm: bool = True,
    ) -> None:
        """Fence geometry already emitted before a Media presentation change."""
        self._library_media_presentation_epoch += 1
        if owner is None:
            self._library_media_current_owner = None
            self._library_media_geometry_floor_owner_identity = None
            self._library_media_geometry_floor = 0
        else:
            self._library_media_current_owner = owner
            self._library_media_geometry_floor_owner_identity = id(owner)
            latest = owner.latest_geometry
            self._library_media_geometry_floor = (
                latest.revision if latest is not None else 0
            )
        self._library_media_return_settlement = None
        receipt = self._library_pending_list_entry_media_return
        if (
            rearm
            and owner is not None
            and self._library_media_return_candidate(receipt)
        ):
            self._arm_library_media_return_settlement(receipt)

    def _library_media_exact_return_candidate(
        self,
        receipt: _LibraryMediaReturnReceipt | None,
    ) -> bool:
        """Return whether one retained Media coordinate system is unchanged."""
        return bool(
            self._library_media_return_candidate(receipt)
            and receipt is not None
            and receipt.content_signature == self._library_media_content_signature()
            and receipt.layout_signature == self._library_media_layout_signature()
        )

    def _library_media_semantic_row_is_current(
        self,
        receipt: _LibraryMediaReturnReceipt,
        items_host: Vertical,
    ) -> bool:
        """Return whether the receipt's attached row belongs to current Items."""
        return any(
            row.is_attached
            and str(getattr(row, "media_id", "") or "") == receipt.stable_id
            and items_host in row.ancestors
            for row in self.query(".library-media-row")
        )

    def _library_media_request_matches_current_authority(
        self,
        request: _LibraryMediaReturnSettlement,
        receipt: _LibraryMediaReturnReceipt,
        tree: tuple[LibraryBrowseReaderShell, Vertical, LibraryMediaRowScroll],
    ) -> bool:
        """Compare one immutable request with every non-geometry fence."""
        shell, items_host, owner = tree
        return bool(
            request.receipt is receipt
            and request.final_focus_policy == receipt.final_focus_policy
            and request.final_focus_identity == receipt.final_focus_identity
            and request.focus_intent_generation
            == self._library_notes_focus_intent_generation
            and request.compose_generation == self._library_compose_generation
            and request.media_lifecycle_generation
            == self._library_media_lifecycle_generation
            and request.presentation_epoch == self._library_media_presentation_epoch
            and request.content_signature == self._library_media_content_signature()
            and request.layout_signature == self._library_media_layout_signature()
            and request.route_identity == self._library_entry_route_key()
            and request.media_view_identity == self._library_media_view == "list"
            and request.shell_identity == id(shell)
            and request.items_host_identity == id(items_host)
            and request.owner_identity == id(owner)
            and request.focus_anchor
            is self._library_pending_list_entry_focus_anchor
            and self._library_media_live_focus_is_allowed(
                request.focus_anchor,
                receipt.stable_id,
            )
            and self._library_media_current_owner is owner
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            and self._library_media_reader_layout.items_open
            and items_host.display
        )

    def _library_media_live_focus_is_allowed(
        self,
        focus_anchor: Widget | None,
        stable_id: str,
        target: Widget | None = None,
    ) -> bool:
        """Return whether live focus still belongs to one exact return."""
        focused = self.focused
        if focused is None or focused is focus_anchor:
            return True
        guarded_target = target or self._library_notes_programmatic_focus_target
        receipt = self._library_pending_list_entry_media_return
        transient_focus_allowed = bool(
            guarded_target is not None
            and focused is guarded_target
            and self._library_notes_programmatic_focus_target is guarded_target
            and receipt is not None
            and self._library_media_focus_target_matches_receipt(
                focused,
                receipt,
                stable_id,
            )
        )
        return transient_focus_allowed or bool(
            receipt is not None
            and self._library_media_successful_focus_is_allowed(
                receipt,
                stable_id,
            )
        )

    def _library_media_successful_focus_is_allowed(
        self,
        receipt: _LibraryMediaReturnReceipt,
        stable_id: str,
    ) -> bool:
        """Recognize exact-settled focus for this outer arm only."""
        ownership = self._library_media_successful_focus_ownership
        if ownership is None:
            return False
        request = ownership.request
        target = ownership.target
        return bool(
            self._library_pending_list_entry_focus
            and self._library_pending_list_entry_media_return is receipt
            and ownership.outer_generation
            == self._library_list_entry_focus_generation
            and request.receipt is receipt
            and request.request_id <= self._library_media_return_request_id
            and request.focus_intent_generation
            == self._library_notes_focus_intent_generation
            and request.route_identity == self._library_entry_route_key()
            and request.media_view_identity == self._library_media_view == "list"
            and request.final_focus_policy == receipt.final_focus_policy
            and request.final_focus_identity == receipt.final_focus_identity
            and request.receipt.stable_id == stable_id
            and ownership.selected_media_id == self._selected_media_id == stable_id
            and self.focused is target
            and self._library_media_focus_target_matches_receipt(
                target,
                receipt,
                stable_id,
            )
        )

    def _bind_library_media_settlement_deadline(self, request_id: int) -> None:
        """Bind the outer deadline to its Media request and focus generation."""
        deadline = self._library_list_entry_focus_deadline
        if deadline is None or not self._library_pending_list_entry_focus:
            return
        if self._library_list_entry_focus_timer is not None:
            self._library_list_entry_focus_timer.stop()
        remaining = max(0.0, deadline - time.monotonic())
        self._library_list_entry_focus_timer = self.set_timer(
            remaining,
            partial(
                self._expire_library_media_return_settlement,
                request_id,
                self._library_list_entry_focus_generation,
            ),
        )

    def _settle_library_media_return_from_geometry(
        self,
        request: _LibraryMediaReturnSettlement,
        owner: LibraryMediaRowScroll,
        geometry: LibraryMediaRowGeometry,
    ) -> bool:
        """Commit one honest scroll/focus outcome from current-owner geometry."""
        if (
            self._library_media_return_settlement is not request
            or self._library_media_return_settlement.request_id != request.request_id
        ):
            return False
        tree = self._library_media_settlement_tree()
        receipt = self._library_pending_list_entry_media_return
        if (
            tree is None
            or receipt is None
            or tree[2] is not owner
            or not self._library_media_request_matches_current_authority(
                request,
                receipt,
                tree,
            )
            or geometry.revision <= request.exclusive_geometry_floor
            or owner.latest_geometry != geometry
            or (owner.size, owner.virtual_size, owner.container_size)
            != (geometry.size, geometry.virtual_size, geometry.container_size)
        ):
            return False
        if self._media_state.has_return_outcome(request.request_id, geometry.revision):
            return True
        desired = request.receipt.scroll_offset
        if desired is None:
            return False
        revised = not self._library_media_exact_return_candidate(request.receipt)
        if not revised and request.receipt.stable_id != self._selected_media_id:
            return False
        if revised:
            desired = (
                min(desired[0], int(owner.max_scroll_x)),
                min(desired[1], int(owner.max_scroll_y)),
            )
            outcome: _LibraryMediaSettlementOutcome = "clamped-after-revision"
        else:
            if (
                desired[0] > int(owner.max_scroll_x)
                or desired[1] > int(owner.max_scroll_y)
            ):
                return False
            outcome = "exact-settled"
        committed = self._commit_library_media_return(
            request,
            owner,
            geometry,
            desired,
            outcome,
        )
        if committed and revised:
            self._disarm_library_list_entry_focus()
        return committed

    def _expire_library_media_return_settlement(
        self,
        request_id: int,
        outer_generation: int,
    ) -> None:
        """Finish one ABA-bound outer arm without inferring layout readiness."""
        if (
            request_id != self._library_media_return_request_id
            or outer_generation != self._library_list_entry_focus_generation
        ):
            return
        request = self._library_media_return_settlement
        if request is not None and request.request_id != request_id:
            return
        receipt = self._library_pending_list_entry_media_return
        if request is None:
            row_return = self._media_state.settled_row_return(receipt, outer_generation)
            if (
                row_return is not None
                and self.focused is None
                and any(
                    canvas.has_pending_recompose_callback
                    for canvas in self.query("#library-media-canvas")
                )
            ):
                self._arm_library_list_entry_focus(media_return=row_return)
            else:
                self._disarm_library_list_entry_focus()
            return
        tree = self._library_media_settlement_tree()
        if (
            tree is None
            or receipt is None
            or not self._library_media_request_matches_current_authority(
                request,
                receipt,
                tree,
            )
        ):
            self._disarm_library_list_entry_focus()
            return

        owner = tree[2]
        geometry = owner.latest_geometry
        committed = False
        if (
            geometry is not None
            and geometry.revision > request.exclusive_geometry_floor
            and (owner.size, owner.virtual_size, owner.container_size)
            == (geometry.size, geometry.virtual_size, geometry.container_size)
        ):
            desired = request.receipt.scroll_offset
            if desired is not None:
                committed = self._commit_library_media_return(
                    request,
                    owner,
                    geometry,
                    (
                        min(desired[0], int(owner.max_scroll_x)),
                        min(desired[1], int(owner.max_scroll_y)),
                    ),
                    "clamped-after-settlement-failure",
                    allow_reused_geometry=True,
                )
        if not committed:
            self._library_media_last_settlement_outcome = (
                request.request_id,
                "layout-settlement-failed",
                geometry.revision if geometry is not None else None,
            )
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(
                "Media return layout did not settle before its deadline.",
                severity="warning",
            )
        self._disarm_library_list_entry_focus()

    @on(LibraryMediaRowGeometryChanged)
    def _handle_library_media_row_geometry_changed(
        self,
        event: LibraryMediaRowGeometryChanged,
    ) -> None:
        """Settle only from the current attached Media row-scroll owner."""
        event.stop()
        tree = self._library_media_settlement_tree()
        if tree is None or tree[2] is not event.owner:
            return
        self._adopt_library_media_row_owner(event.owner)
        receipt = self._library_pending_list_entry_media_return
        if not self._library_media_return_candidate(receipt):
            return
        request = self._arm_library_media_return_settlement(
            receipt,
            consume_latest_geometry=False,
        )
        if request is not None:
            self._settle_library_media_return_from_geometry(
                request,
                event.owner,
                event.geometry,
            )

    def _mirror_library_media_reader_preference(
        self,
        key: Literal["library_open", "items_open"],
        value: bool,
    ) -> None:
        """Mirror an optimistic manual pane choice into the live app config."""
        app_config = getattr(self.app_instance, "app_config", None)
        if not isinstance(app_config, dict):
            return
        library_config = app_config.get("library")
        if not isinstance(library_config, dict):
            library_config = {}
            app_config["library"] = library_config
        section_name = "reader" if key == "library_open" else "media_reader"
        section = library_config.get(section_name)
        if not isinstance(section, dict):
            section = {}
            library_config[section_name] = section
        section[key] = value

    def request_library_media_layout_refresh(self, generation: int) -> None:
        """Compatibility alias for callers using the former Media-specific name."""
        self.request_library_reader_layout_refresh(generation)

    @on(MediaShellResized)
    def _resize_library_media_reader_shell(self, event: MediaShellResized) -> None:
        """Resolve a mounted shell after Textual assigns its real width."""
        event.stop()
        if self._library_selected_row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS:
            self._sync_library_conversation_reader_layout_from_shell()
        elif (
            self._library_selected_row_id
            in (LIBRARY_ROW_BROWSE_NOTES, LIBRARY_ROW_CREATE_NOTE)
            and self._library_notes_source == LIBRARY_NOTES_SOURCE_DATABASE
        ):
            self._sync_library_notes_reader_layout_from_shell()
        elif self._library_selected_row_id in {
            LIBRARY_ROW_BROWSE_PROMPTS,
            LIBRARY_ROW_CREATE_PROMPT,
        }:
            self._sync_library_prompts_reader_layout_from_shell()
        elif self._library_selected_row_id in {
            LIBRARY_ROW_BROWSE_SKILLS,
            LIBRARY_ROW_CREATE_SKILL,
        }:
            self._sync_library_skills_reader_layout_from_shell()
        else:
            self._reconcile_library_media_stage_presentation()
            self._sync_library_media_reader_layout_from_shell()
            receipt = self._library_pending_list_entry_media_return
            if self._library_media_return_candidate(receipt):
                # Shell lifecycle establishes the replacement identity fences;
                # only owner Resize geometry may complete the request.
                self._arm_library_media_return_settlement(receipt)

    def _library_media_viewer_substate_active(self) -> bool:
        """True while the media viewer's edit/delete-confirm/analysis-edit
        sub-state is the live view (task-2856 review round 3).

        All three sub-states leave ``_library_media_view == "viewer"``
        unchanged (see ``handle_library_media_edit`` etc.), so they are
        otherwise indistinguishable from the plain read-only viewer to
        ``_register_footer_shortcuts`` -- but ``action_library_media_viewer_
        back`` only steps back ONE level while any of these is set (to the
        plain viewer, not the list), so the footer must not claim "back to
        list" while this is true.
        """
        return (
            self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            and self._library_media_view == "viewer"
            and (
                self._library_media_editing
                or self._library_media_confirming_delete
                or self._library_media_editing_analysis
            )
        )

    def _disarm_library_media_return_for_route_change(self) -> None:
        """Clear all transient Media-return state at an admitted route exit."""
        self._disarm_library_list_entry_focus()
        self._library_media_last_settlement_outcome = None
        self._library_notes_programmatic_focus_target = None

    async def _apply_library_media_active_surface(self) -> None:
        """Synchronize the permanent Media Reader without replacing Items.

        Shared completion seam for the media open click and the media
        detail worker (task-21116). Skips entirely when the media surface
        no longer owns the route -- the fetched detail is retained state,
        and rebuilding an unrelated mounted surface is the TASK-15706
        transition stomp.

        The Trash view is one of those "no longer owns it" cases (review
        round, M1): it is a distinct surface with its own updater
        (``_sync_library_canvas(self, "media-trash")``), so a media-detail
        worker landing after the user pressed "Trash" must leave it alone
        rather than remount it and drop its selection.

        Returns:
            None.
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA:
            return
        self._sync_library_media_surfaces_or_recompose()

    async def _apply_library_media_list_return(
        self,
        media_return: _LibraryMediaReturnReceipt | None,
    ) -> None:
        """Project the viewer-to-list return and arm the list entry focus.

        Args:
            media_return: The exited viewer's origin row id and list scroll
                offset, captured by ``_open_library_media_viewer``.

        Returns:
            None.
        """
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._library_media_view == "trash"
        ):
            return
        await self._apply_library_open_item_surface(
            self._build_library_media_active_child,
            then=partial(self._finish_library_media_list_return, media_return),
        )

    def _finish_library_media_list_return(
        self,
        media_return: _LibraryMediaReturnReceipt | None,
    ) -> None:
        """Arm row/scroll/focus only after the normal Media child is mounted."""
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._library_media_view != "list"
        ):
            return
        if not self._media_state.reader_layout.items_open:
            self._sync_library_media_reader_layout_from_shell(priority="items")
        self._register_footer_shortcuts()
        viewer = self._mounted_library_media_viewer()
        if viewer is not None:
            self._sync_library_media_viewer_state(viewer)
        self._arm_library_list_entry_focus(media_return=media_return)

    def _selected_media_handoff_payload(self) -> ChatHandoffPayload | None:
        """Build the Console handoff payload for the open Library media item.

        Mirrors ``_selected_conversation_handoff_payload``, but reads the
        currently loaded media detail (``_library_media_detail``) instead of
        a selected browser row -- the media viewer's "Use in Console" action
        stages whatever item is open in the in-canvas viewer, not a row
        selection from the list.

        Returns:
            A ``ChatHandoffPayload`` staging the open media item as Console
            context, or None when no media item is currently loaded.
        """
        detail = self._library_media_detail
        if not isinstance(detail, Mapping):
            return None
        # task-22208: memoized -- this runs inside the viewer sync's
        # unchanged compare (console representation) on every interaction.
        viewer = self._library_media_viewer_state_cached(detail)
        external_detail = self._library_media_reader_session.external_detail
        media_id = (
            self._library_media_reader_session.loaded_id
            if external_detail
            else viewer.media_id or self._safe_text(self._selected_media_id)
        )
        if not media_id:
            return None
        title = viewer.title or "Untitled source"
        media_type = (
            self._safe_text(detail.get("type"))
            or self._safe_text(detail.get("media_type"))
            or "unknown"
        )
        content = viewer.content
        excerpt = content[:LIBRARY_MEDIA_HANDOFF_EXCERPT_CHARS]
        body_truncated = len(content) > LIBRARY_MEDIA_HANDOFF_EXCERPT_CHARS
        # Evidence is capped again in Console; keep stored text ahead of
        # potentially long titles/keywords so metadata cannot consume its budget.
        body_lines = [
            "Content excerpt:",
            excerpt if excerpt else "No stored content.",
            "",
            f"Media: {title}",
            f"Media ID: {media_id}",
        ]
        body_lines.extend(
            line
            for line in viewer.metadata_lines
            if line.startswith(("Type:", "Author:", "Keywords:"))
        )
        body_lines.append(
            f"Source authority: {'server' if external_detail else 'local'}"
        )
        body = "\n".join(body_lines)
        return ChatHandoffPayload(
            source="library",
            item_type="media",
            title=title,
            body=body,
            body_truncated=body_truncated,
            source_id=media_id,
            display_summary=f"Media staged: {title}",
            suggested_prompt="Use this media as source context for my next question.",
            runtime_backend="server" if external_detail else "local",
            source_owner="server" if external_detail else "local",
            source_selector_state="server" if external_detail else "local",
            discovery_owner="media",
            discovery_entity_id=media_id,
            metadata={
                "media_id": media_id,
                "media_title": title,
                "media_type": media_type,
                "source_authority": "server" if external_detail else "local",
            },
        )

    def _library_media_console_representation(self) -> str:
        """Describe the exact media representation chosen by the handoff builder."""
        payload = self._selected_media_handoff_payload()
        if payload is None:
            return "Unavailable until a media item is loaded"
        if "No stored content." in payload.body:
            return "Metadata only (no stored text)"
        return (
            "Stored text excerpt (truncated)"
            if payload.body_truncated
            else "Complete stored text excerpt"
        )

    def _build_library_media_state(self) -> LibraryMediaCanvasState:
        """Build Media rows only from the controller's retained exact page."""
        controller = self._library_media_browse_controller
        if controller.applied_result is None:
            return build_library_media_state(
                (),
                active_type=self._library_media_type_filter,
                selected_id=self._selected_media_id,
                select_mode=self._library_media_select_mode,
                selected_ids=self._library_media_row_selection.ids,
                confirming_bulk_delete=self._library_media_confirming_bulk_delete,
                delete_receipt_count=len(self._library_media_delete_receipt_ids),
                delete_receipt_undo_failure=(
                    self._library_media_delete_receipt_undo_failure
                ),
                type_choices_visible=self._library_media_type_choices_visible,
                keyword_choices_visible=self._media_state.keyword_choices_visible,
                review_dismiss_receipt_name=self._review_dismiss_receipt_name(),
                **self._library_media_analyze_receipt_fields(),
            )
        state = build_library_media_browse_state(
            controller.applied_result,
            type_options=controller.type_options,
            retained_items=self._decorate_library_media_reviewed(
                controller.retained_items
            ),
            selected_id=self._selected_media_id,
            select_mode=self._library_media_select_mode,
            selected_ids=self._library_media_row_selection.ids,
            confirming_bulk_delete=self._library_media_confirming_bulk_delete,
            delete_receipt_count=len(self._library_media_delete_receipt_ids),
            delete_receipt_undo_failure=(
                self._library_media_delete_receipt_undo_failure
            ),
            type_choices_visible=self._library_media_type_choices_visible,
            keyword_choices_visible=self._media_state.keyword_choices_visible,
            sort_choices_visible=self._library_media_sort_choices_visible,
            review_dismiss_receipt_name=self._review_dismiss_receipt_name(),
            **self._library_media_analyze_receipt_fields(),
            loading_id=(
                (self._library_media_reader_session.selected_id or "")
                if self._library_media_reader_session.pending_request is not None
                else ""
            ),
            loaded_id=self._library_media_reader_session.loaded_id or "",
            # TASK-34000.32 (L-16): the marker reads the fact the Reader is
            # built from; the highlight hold below keeps ``loaded_id``.
            marked_loaded_id=self._library_media_loaded_marker_id(),
            # TASK-34000.18: see ``_library_media_reader_holds_highlight``.
            hold_reader_item=self._library_media_reader_holds_highlight(),
            # task-32350: the rail's unfiltered Media total, for the scope
            # line's "N of M".
            unfiltered_total=self._library_media_unfiltered_total,
        )
        if controller.loading and controller.inflight_scope is not None:
            state = dataclasses.replace(state, query=controller.inflight_scope.query)
        return state

    def _library_media_loaded_marker_id(self) -> str:
        """The Items row that may say "loaded": only the Reader's (L-16).

        TASK-34000.32: the marker read ``reader_session.loaded_id``, which
        outlives the detail it names. A rail press while the next row was
        still loading reset the Reader to its empty copy (``detail`` None)
        and left that id behind, so the previous row said "loaded" beside
        ``READER_EMPTY_COPY``. The Reader is built from
        ``detail``; so is the marker. While another row loads, the old
        detail is still on screen under the pending banner, so its row
        keeps the marker. Only the marker reads this; TASK-34000.18's
        highlight hold keeps reading ``loaded_id``.

        Returns:
            The loaded canonical id while a detail is held, else "".
        """
        if not isinstance(self._library_media_detail, Mapping):
            return ""
        return self._library_media_reader_session.loaded_id or ""

    def _library_media_analyze_receipt_fields(self) -> dict[str, Any]:
        """Canvas inputs for the bulk-Analyze receipt (task-28007 AC#3/AC#4).

        (final review, I-2) An Import-origin run ("Analyze N skipped")
        drives the SAME screen-owned counters, so without this guard its
        progress rendered as a Media receipt on a canvas the user never
        started it from -- and that receipt's "Retry failed" re-ran those
        ids as a MEDIA run, leaving the Import rows still saying
        "analysis failed" and still counting in ``N``. The Import surface
        reports itself, per row, with its own disabled action for
        progress; the Media canvas shows nothing for that run.
        """
        if (
            getattr(self, "_library_media_analyze_origin", _ANALYZE_ORIGIN_MEDIA)
            == _ANALYZE_ORIGIN_IMPORT
        ):
            return {
                "analyze_receipt_total": 0,
                "analyze_receipt_done": 0,
                "analyze_receipt_failed": 0,
                "analyze_receipt_running": False,
                "analyze_choice_count": 0,
            }
        choice = self._library_media_analyze_choice
        return {
            # On the armed-choice path the total IS the pressed selection
            # ("N of M already analyzed"); no run has set a total yet.
            "analyze_receipt_total": (
                len(choice[0])
                if choice is not None
                else self._library_media_analyze_total
            ),
            "analyze_receipt_done": self._library_media_analyze_done,
            "analyze_receipt_failed": len(self._library_media_analyze_failed_ids),
            "analyze_receipt_running": self._library_media_analyze_running,
            "analyze_choice_count": (
                0 if choice is None else len(choice[0]) - len(choice[1])
            ),
        }

    def _library_media_analyze_reason(self) -> str:
        """Why bulk Analyze is off, memoised for one select-mode session.

        task-28007 AC#4: the bulk action wears the same sentence the
        Reader's Generate does (AC#5), but this one is read on EVERY media
        canvas sync, and ``resolve_ingest_analysis_provider`` is not free
        (Anthropic ``claude_subscription`` readiness shells out to the
        macOS keychain behind a 5s TTL). So it is resolved once per
        select-mode entry and dropped on exit -- the gesture itself
        re-resolves, so a provider configured mid-session is never refused
        on a stale memo.

        Returns:
            The resolver's reason while select mode is on and no provider
            is ready; "" otherwise.
        """
        if not self._library_media_select_mode:
            self._library_media_analyze_reason_cache = None
            return ""
        if self._library_media_analyze_reason_cache is None:
            self._library_media_analyze_reason_cache = (
                self._library_media_analysis_provider_reason()
            )
        return self._library_media_analyze_reason_cache

    def _library_media_canvas_presentation(self) -> dict[str, Any]:
        """Return controller-owned inputs shared by every Media canvas path."""
        controller = self._library_media_browse_controller
        # TASK-34000.18 fix round 2 (minor): this is the LIST canvas's own
        # presentation (its preview is ``show_preview: False`` below, so the
        # value is inert today) -- it reads the list selection, not the
        # Reader's target the viewer resolves through
        # ``_library_media_selected_backing_id``.
        raw_backing_id = (
            self._library_media_backing_id(self._selected_media_id)
            if self._selected_media_id
            else None
        )
        backing_id = (
            raw_backing_id if type(raw_backing_id) is int and raw_backing_id > 0 else None
        )
        db = getattr(self.app_instance, "media_db", None)
        can_rename = self._library_media_can_rename_speakers(db, backing_id)
        return {
            "pager": controller.pager,
            "type_options": self._library_media_type_options(),
            # Final review M-3: not ``stale_copy`` -- a failed Retry
            # overwrites that with "Couldn't retry · <reason>", which does
            # not explain why every OTHER gated action (Export, sort, ...)
            # is disabled. ``stale_reason`` names why the page went stale
            # and a failed retry never touches it.
            "stale_action_reason": (
                controller.stale_reason if controller.freshness == "stale" else ""
            ),
            "mutation_action_reason": (
                "Media change in progress."
                if self._library_media_bulk_delete_in_flight
                else ""
            ),
            "analysis_action_reason": self._library_media_analyze_reason(),
            # task-31632: the page-or-facet load failure the canvas paints as
            # ONE recovery callout, Retry inside it. ``None`` whenever the
            # last load of each fence succeeded.
            "load_failure": controller.failure,
            # task-31635 fix round 1: the NARROWER predicate the list-wide
            # actions gate on -- a failure with no rows behind it. The
            # callout above is broader on purpose (a page failure retains
            # its rows); those rows still export fine.
            "list_unselectable": self._library_media_list_unselectable(),
            "compact": False,
            "show_preview": False,
            # Task 8 (meeting diarization spec): whether the selected item is
            # a finished meeting recording whose speakers can still be
            # renamed, plus what a canvas needs to actually do that (the
            # real DB and the resolved backing id -- `media_db`/
            # `speaker_rename_media_id` are harmless when `can_rename` is
            # False; the canvas only uses them when it's True).
            "can_rename_speakers": can_rename,
            "media_db": db,
            "speaker_rename_media_id": backing_id,
        }

    @staticmethod
    def _bounded_library_media_trash_title(title: str, limit: int = 80) -> str:
        """Bound mutation receipts without changing confirmation identity."""
        readable = str(title).strip()
        if len(readable) <= limit:
            return readable
        return f"{readable[: limit - 3].rstrip()}..."

    @staticmethod
    def _valid_library_media_trash_delete_ack(
        result: Any,
        *,
        media_id: int,
    ) -> bool:
        """Accept only the local delete contract for the captured identity."""
        if not isinstance(result, Mapping):
            return False
        acknowledged_id = result.get("media_id")
        return (
            result.get("ok") is True
            and type(acknowledged_id) is int
            and acknowledged_id == media_id
        )

    @staticmethod
    def _restore_library_media_scope(state: Mapping[str, Any]) -> MediaBrowseScope:
        """Return one strict dispatch-safe applied Media scope from saved state."""
        saved = state.get("library_media_scope")
        raw = saved if type(saved) is dict else {}
        query = raw.get("query", "")
        media_type = raw.get("media_type")
        sort_by = raw.get("sort_by", "last_modified_desc")
        page = raw.get("page", 1)
        if type(query) is not str:
            query = ""
        if media_type is not None and type(media_type) is not str:
            media_type = None
        if type(sort_by) is not str:
            sort_by = "last_modified_desc"
        if type(page) is not int or page < 1:
            page = 1
        else:
            try:
                MediaBrowseScope(page=page)
            except ValueError:
                page = 1
        try:
            return MediaBrowseScope(
                query=query,
                media_type=media_type,
                sort_by=sort_by,
                page=page,
            )
        except (TypeError, ValueError):
            return MediaBrowseScope()

    def _focus_library_media_page_control(self, invoked: str) -> None:
        """Restore pager focus without ever landing on a disabled control."""
        opposite = {
            "#library-media-previous": "#library-media-next",
            "#library-media-next": "#library-media-previous",
            "#library-media-retry": "#library-media-type-filter",
        }[invoked]
        for selector in (invoked, opposite, "#library-media-type-filter"):
            try:
                control = self.query_one(selector)
            except (NoMatches, QueryError):
                continue
            if not getattr(control, "disabled", False):
                control.focus()
                return

    def _cancel_library_media_selection_settlement(self) -> None:
        """Cancel delayed traversal and invalidate its request generation."""
        if self._library_media_selection_timer is not None:
            self._library_media_selection_timer.stop()
            self._library_media_selection_timer = None
        session = self._library_media_reader_session
        if session.pending_request is None:
            return
        self._library_media_reader_session = LibraryMediaReaderSessionState(
            selected_id=session.loaded_id,
            selected_backing_id=session.loaded_backing_id,
            selected_title=session.loaded_title,
            loaded_id=session.loaded_id,
            loaded_backing_id=session.loaded_backing_id,
            loaded_title=session.loaded_title,
            request_generation=session.request_generation + 1,
            mode=session.mode,
        )

    def _dispatch_library_media_detail_request(
        self, generation: int, requested_id: str, media_id: str
    ) -> None:
        """Dispatch only the still-current canonical-id/generation request."""
        self._library_media_selection_timer = None
        pending = self._library_media_reader_session.pending_request
        if (
            pending is None
            or pending.generation != generation
            or pending.requested_id != requested_id
            or self._library_media_select_mode
        ):
            return
        self.run_worker(
            self._refresh_library_media_detail(
                media_id,
                request_generation=generation,
                requested_id=requested_id,
            ),
            group="library_media_detail",
        )

    def _select_library_media_reader_row(
        self,
        media_id: str,
        title: str,
        *,
        immediate: bool,
        sync_surfaces: bool = True,
    ) -> None:
        """Select a row now and schedule its generation-fenced detail load."""
        identity = self._library_media_reader_identity(media_id)
        if identity is None:
            return
        canonical_id, backing_id = identity
        current = self._library_media_reader_session
        # TASK-34000.22 fix round 2 (R2-2): the ONE guard, ahead of the
        # preamble -- while an authoring form holds unsaved text the
        # Reader's item is PINNED (I-2): no route (a user gesture, which
        # says why at its own seam, or an automatic one: a focus move's
        # settle select, a typed filter's select-first, a restored
        # selection, a review-set walk) moves it off the form, and a refused
        # move must not capture progress, re-arm the scroll restore or stop
        # the settle timer either. Silent here; the gestures toast.
        if canonical_id != current.selected_id and self._library_media_editor_dirty():
            return
        self._capture_library_media_loaded_progress()
        self._library_media_progress_restored_id = None
        if (
            not immediate
            and current.selected_id == canonical_id
            and current.pending_request is not None
        ):
            return
        if self._library_media_selection_timer is not None:
            self._library_media_selection_timer.stop()
            self._library_media_selection_timer = None
        if canonical_id != current.selected_id:
            # TASK-34000.24: the "Use in Console" link receipt is per item --
            # opening another item drops it (the conversation reader's
            # per-load rule); a reload of the SAME item (retry, re-entry
            # from Console) keeps a receipt that is still true.
            self._library_media_link_receipt = None
            # TASK-34000.22: the authoring drafts are per item too. A dirty
            # one is refused just above; a CLEAN one (opened, untouched)
            # must not be composed over the NEXT item's form, where it
            # would read as that item's unsaved change.
            self._library_media_edit_draft = None
            self._library_media_analysis_draft = None
        self._selected_media_id = canonical_id
        self._library_media_view = "viewer"
        # TASK-34000.18 fix round 2: selected for the Reader -- it holds the
        # highlight until the user's next scope change.
        self._library_media_highlight_held_by_reader = True
        self._library_media_reader_session = begin_selection(
            current,
            canonical_id,
            backing_id,
            title,
            immediate=immediate,
        )
        pending = self._library_media_reader_session.pending_request
        assert pending is not None
        if sync_surfaces:
            # M-2: the row patch is the sync wrapper's own tail now
            # (``_sync_library_media_surfaces_or_recompose``); only the
            # no-canvas fallback is still this call site's to make.
            if not self.query("#library-media-canvas"):
                self._sync_library_media_browse_state(None)
            self._sync_library_media_viewer_or_recompose()
        # task-31979: selecting flips the view to "viewer", so the Reader now
        # holds a document (or its loading banner) and must reclaim the width
        # the list-view widening handed to the Items list. The in-place viewer
        # patch above does not re-run the resolver.
        if immediate:
            self._hand_the_list_stage_to_the_reader()
        self._restore_library_media_reader_width_on_open(keep_items_stage=not immediate)
        if immediate:
            self._dispatch_library_media_detail_request(
                pending.generation, pending.requested_id, canonical_id
            )
            return
        self._library_media_selection_timer = self.set_timer(
            SELECTION_SETTLE_SECONDS,
            partial(
                self._dispatch_library_media_detail_request,
                pending.generation,
                pending.requested_id,
                canonical_id,
            ),
        )

    def _request_library_media_facets(self) -> Any | None:
        return self._library_media_browse_controller.request_facets(
            fingerprint=self._library_media_browse_controller.requested_scope.fingerprint
        )

    def _request_library_media_filter(
        self, query: str, *, clear_type: bool = False
    ) -> None:
        """Request authoritative search while preserving the unfiltered anchor.

        Args:
            query: The filter text to apply; "" restores the unfiltered
                anchor scope and its previous selection.
            clear_type: Also drop the applied type facet (task-32350). The
                scope line's Clear clears the whole scope it states; the
                toolbar's "Clear filter" clears only the filter it names.
        """
        query = self._safe_text(query, max_length=200).strip()
        controller = self._library_media_browse_controller
        applied = controller.applied_scope or controller.mutation_refresh_scope
        # Qodo review: the scope line and its Clear are derived from the
        # APPLIED result, so a failed browse leaves a visible Clear whose
        # REQUESTED scope is already the target. Testing the requested scope
        # alone made every later press of that still-visible button a no-op,
        # with no way to retry. Suppress only when the page the user is
        # actually looking at is already there too.
        def _is_target(scope: Any) -> bool:
            return query == scope.query and not (
                clear_type and scope.media_type is not None
            )

        if _is_target(controller.requested_scope) and _is_target(applied):
            return
        self._clear_library_media_selection_for_scope_change()
        if query:
            if not applied.query:
                self._library_media_unfiltered_scope = applied
                self._library_media_unfiltered_selected_id = self._selected_media_id
            self._library_media_filter_select_first = True
            scope = dataclasses.replace(applied, query=query, page=1)
        else:
            self._library_media_filter_restore_id = (
                self._library_media_unfiltered_selected_id
            )
            self._library_media_filter_select_first = False
            scope = self._library_media_unfiltered_scope
        if clear_type:
            scope = dataclasses.replace(scope, media_type=None, page=1)
        self._request_library_media_browse(
            scope,
            focus_identity="#library-media-filter",
        )

    @on(Input.Changed, "#library-media-filter")
    def handle_library_media_filter_changed(self, event: Input.Changed) -> None:
        """Debounce Media search through the authoritative browse controller."""
        self._media_state.clear_pending_row_focus()
        self._stop_library_media_filter_timer()
        self._library_media_filter_timer = self.set_timer(
            MEDIA_FILTER_DEBOUNCE_SECONDS,
            partial(self._request_library_media_filter, event.value),
        )

    @on(Input.Submitted, "#library-media-filter")
    def handle_library_media_filter_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self._stop_library_media_filter_timer()
        self._request_library_media_filter(event.value)

    def _clear_library_media_filter(self, *, clear_type: bool) -> None:
        """Drop the applied filter, and the type facet when asked.

        Args:
            clear_type: True for the scope line's Clear, which clears the
                whole scope that line states; False for the toolbar's
                "Clear filter", which clears only the filter it names.
        """
        self._stop_library_media_filter_timer()
        # task-32350 AC#2: clearing the applied filter clears the box and draft ownership.
        box = self.query("#library-media-filter")
        if box:
            box.first(Input).value = ""
        for canvas in self.query("#library-media-canvas"):
            if hasattr(canvas, "reset_filter_edit_ownership"):
                canvas.reset_filter_edit_ownership()
        self._request_library_media_filter("", clear_type=clear_type)

    @on(Button.Pressed, "#library-media-filter-clear")
    def handle_library_media_filter_clear(self, event: Button.Pressed) -> None:
        event.stop()
        self._clear_library_media_filter(clear_type=False)

    @on(Button.Pressed, "#library-media-scope-clear")
    def handle_library_media_scope_clear(self, event: Button.Pressed) -> None:
        """Clear the whole scope the scope line states (task-32350).

        Args:
            event: Press of the scope line's "Clear", routed here by the
                canvas. Stopped so the shared list-row handlers never see
                it; the toolbar's "Clear filter" has its own handler
                because the two clear different things.
        """
        event.stop()
        self._clear_library_media_filter(clear_type=True)

    def _load_library_media_list_if_needed(self) -> None:
        """Load the exact list after a direct viewer had no applied page."""
        controller = self._library_media_browse_controller
        if controller.applied_result is not None:
            return
        self._request_library_media_browse(
            controller.mutation_refresh_scope,
            focus_identity="#library-media-row-0",
        )
        self._request_library_media_facets()

    def _request_library_media_page(
        self, page: int, *, focus_identity: str | None
    ) -> Any | None:
        """Request one page from the complete last-applied Media scope."""
        self._clear_library_media_selection_for_scope_change()
        return self._request_library_media_browse(
            self._library_media_browse_controller.scope_for_page(page),
            focus_identity=focus_identity,
        )

    def _retry_library_media_browse(self, *, focus_identity: str | None) -> Any | None:
        """Retry the latest requested Media draft with a fresh generation."""
        return self._library_media_browse_controller.retry(
            focus_identity=focus_identity
        )

    def _library_media_trash_canvas_presentation(self) -> dict[str, Any]:
        """Return screen-owned Trash controls without re-deriving page authority."""
        controller = self._library_media_trash_browse_controller
        state = controller.state
        applied = state.applied_result
        applied_scope = applied.scope if applied is not None else MediaTrashScope()
        scope_parts: list[str] = []
        if applied_scope.query:
            scope_parts.append(f"Query: {applied_scope.query}")
        if applied_scope.media_type is not None:
            scope_parts.append(f"Type: {applied_scope.media_type}")

        mutation_in_flight = bool(
            state.mutation_pending or self._library_media_bulk_delete_in_flight
        )
        action_disabled_reason = self._library_media_trash_action_disabled_reason()
        return {
            "pager": controller.pager,
            "types": state.types,
            "query_draft": self._library_media_trash_query_draft,
            "applied_scope_label": " · ".join(scope_parts),
            "applied_type": applied_scope.media_type,
            "type_choices_visible": self._library_media_trash_type_choices_visible,
            "action_disabled_reason": action_disabled_reason,
            "retry_visible": self._library_media_trash_retry_visible(),
            "controls_disabled_reason": (
                "Trash is refreshing." if mutation_in_flight else ""
            ),
            "confirmation_target": state.confirmation_target,
            "commit_pending": state.mutation_pending,
        }

    def _focus_library_media_trash_intent(self) -> None:
        """Validate the mounted target, then defer through one paint cycle."""
        self._library_notes_restoring_focus = False
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._library_media_view != "trash"
        ):
            return
        # Lazy: ADR-097 payload.
        from .library_media_focus_preservation import wanted_trash_focus

        generation = self._library_notes_focus_intent_generation
        identity = wanted_trash_focus(self._media_state, generation)
        if (
            identity is None
            or self._resolve_library_media_trash_focus_target(identity) is None
        ):
            return
        self.call_after_refresh(
            self._focus_library_media_trash_after_paint,
            identity,
            generation,
        )

    def _resolve_library_media_trash_focus_target(self, identity: str) -> Widget | None:
        """Reacquire the first current, enabled control for an identity."""
        for selector in self._library_media_trash_focus_selectors(identity):
            try:
                target = self.query_one(selector, Widget)
            except (NoMatches, QueryError):
                continue
            if not getattr(target, "disabled", False) and target.can_focus:
                return target
        return None

    def _focus_library_media_trash_after_paint(
        self, identity: str, generation: int
    ) -> None:
        """Reacquire immediately before focusing after compositor paint."""
        # Lazy: ADR-097 payload.
        from .library_media_focus_preservation import (
            count_trash_user_focus,
            wanted_trash_focus,
        )

        count_trash_user_focus(self.focused)
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._library_media_view != "trash"
            or generation != self._library_notes_focus_intent_generation
            or identity != wanted_trash_focus(self._media_state, generation)
        ):
            return
        target = self._resolve_library_media_trash_focus_target(identity)
        if target is None or self.focused is target:
            return
        self._library_notes_programmatic_focus_target = target
        # Not ``target.focus()``: that queues the move behind a click or Tab
        # the app already holds, and would take focus back from it.
        self.set_focus(target)
        if self.focused is target:
            self._media_state.counted_focus = target
        else:
            self._library_notes_programmatic_focus_target = None

    def _library_media_image_preview_capable(self) -> bool:
        """Return whether this runtime can present terminal image previews."""
        if self._library_media_preview_factory_injected:
            return True
        try:
            return not bool(self.app.is_headless)
        except Exception:
            return False

    def _schedule_library_media_image_preview(
        self,
        *,
        request_generation: int,
        canonical_id: str,
        backing_id: int | str,
        detail: Mapping[str, Any],
        force: bool = False,
    ) -> None:
        """Schedule an additive local-original preview without delaying text."""
        if not self._library_media_image_preview_capable():
            return
        if canonical_id in self._library_media_preview_images and not force:
            return
        if self._library_media_preview_loading.get(canonical_id) == request_generation:
            return
        if force:
            self._library_media_preview_images.pop(canonical_id, None)
            self._library_media_preview_status.pop(canonical_id, None)
        self._library_media_preview_loading[canonical_id] = request_generation
        self.run_worker(
            self._load_library_media_image_preview(
                request_generation=request_generation,
                canonical_id=canonical_id,
                backing_id=backing_id,
                detail=detail,
            ),
            group="library_media_image_preview",
        )

    def _library_media_preview_request_is_current(
        self, request_generation: int, canonical_id: str
    ) -> bool:
        """Fence preview projection to the local item that still owns Reader."""
        session = self._library_media_reader_session
        return (
            not session.external_detail
            and session.request_generation == request_generation
            and session.loaded_id == canonical_id
        )

    def _cache_library_media_preview(self, canonical_id: str, image: Any) -> None:
        """Store one decoded preview and evict the oldest cached entry."""
        self._library_media_preview_images.pop(canonical_id, None)
        self._library_media_preview_images[canonical_id] = image
        while (
            len(self._library_media_preview_images) > LIBRARY_MEDIA_PREVIEW_CACHE_LIMIT
        ):
            evicted_id = next(iter(self._library_media_preview_images))
            self._library_media_preview_images.pop(evicted_id, None)
            self._library_media_preview_status.pop(evicted_id, None)
            self._library_media_preview_hidden.discard(evicted_id)
            self._library_media_preview_loading.pop(evicted_id, None)

    async def _load_library_media_image_preview(
        self,
        *,
        request_generation: int,
        canonical_id: str,
        backing_id: int | str,
        detail: Mapping[str, Any],
    ) -> None:
        """Load and decode one eligible local original behind a stale fence."""
        try:
            from ...Widgets.Library.library_media_image_preview import (
                decode_media_image,
                image_preview_eligibility,
                image_preview_expected,
            )

            # Remote details are rejected before even consulting local file
            # seams. This keeps previews strictly local and side-effect free.
            preliminary = image_preview_eligibility(detail, None, backend="local")
            if preliminary.reason == "remote":
                return
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            check_media_file = getattr(service, "check_media_file", None)
            download_media_file = getattr(service, "download_media_file", None)
            if not callable(check_media_file) or not callable(download_media_file):
                return
            file_check = await self._run_library_service_call(
                check_media_file,
                mode="local",
                media_id=backing_id,
                file_type="original",
                isolate_in_worker=True,
            )
            eligibility = image_preview_eligibility(
                detail,
                file_check if isinstance(file_check, Mapping) else None,
                backend="local",
            )
            if not eligibility.eligible:
                # task-30044 (critique P2): the failure chrome is honest only
                # when an image was actually EXPECTED -- a plain document
                # with no image type hint reads as a document, never as a
                # failed image with a Retry button above its text.
                if not self._library_media_preview_request_is_current(
                    request_generation, canonical_id
                ):
                    return
                if eligibility.reason == "unavailable" and image_preview_expected(
                    detail
                ):
                    self._library_media_preview_status[canonical_id] = (
                        "Image preview unavailable — showing complete stored text"
                    )
                    self._sync_library_media_viewer_or_recompose()
                elif (
                    self._library_media_preview_status.pop(canonical_id, None)
                    is not None
                ):
                    # Qodo #2351: an item that STOPPED being image-expected
                    # (edited type, refreshed detail) must also shed any
                    # previously stamped failure text.
                    self._sync_library_media_viewer_or_recompose()
                return
            receipt = await self._run_library_service_call(
                download_media_file,
                mode="local",
                media_id=backing_id,
                file_type="original",
                isolate_in_worker=True,
            )
            content = receipt.get("content") if isinstance(receipt, Mapping) else None
            image = await asyncio.to_thread(decode_media_image, content)
            if not self._library_media_preview_request_is_current(
                request_generation, canonical_id
            ):
                return
            self._cache_library_media_preview(canonical_id, image)
            self._library_media_preview_status.pop(canonical_id, None)
            self._sync_library_media_viewer_or_recompose()
        except Exception:
            logger.opt(exception=True).warning(
                "Failed to load Library media image preview for {}.", canonical_id
            )
            if self._library_media_preview_request_is_current(
                request_generation, canonical_id
            ):
                self._library_media_preview_images.pop(canonical_id, None)
                self._library_media_preview_status[canonical_id] = (
                    "Image preview failed — showing complete stored text"
                )
                self._sync_library_media_viewer_or_recompose()
        finally:
            if (
                self._library_media_preview_loading.get(canonical_id)
                == request_generation
            ):
                self._library_media_preview_loading.pop(canonical_id, None)

    def _recompose_library_media_detail_if_unrendered(self) -> None:
        """Project the media surface unless a compose already rendered the
        current media detail.

        task-21116: the projection is the targeted media canvas-child swap
        (``_apply_library_media_active_surface``), not the retired
        whole-screen recompose -- and it skips entirely when the media
        surface no longer owns the route (the TASK-15706 rule: an async
        completion must not rebuild a surface that is transitioning away;
        the fetched detail stays cached for the next media entry).
        """
        if not self.is_mounted:
            return
        if (
            self._library_media_view == "viewer"
            and self._library_media_detail is not None
            and self._library_media_composed_detail is self._library_media_detail
        ):
            return
        self.call_next(self._apply_library_media_active_surface)

    async def _fetch_library_media_highlights(
        self, media_id: str
    ) -> list[dict[str, Any]]:
        """Fetch reading highlights for a Library media item from the local scope service.

        Guards against an unavailable ``list_highlights`` service or a failed
        call the same way ``_refresh_library_media_detail`` guards the detail
        fetch: any failure yields an empty list rather than raising, so a
        highlights outage never blocks the rest of the viewer from loading.

        Args:
            media_id: The Library media item id to fetch highlights for.

        Returns:
            The fetched highlights list, or an empty list when the service
            is unavailable or the fetch fails.
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        list_highlights = getattr(service, "list_highlights", None)
        if not callable(list_highlights):
            return []
        service_media_id = self._library_media_backing_id(media_id)
        try:
            highlights = await self._run_library_service_call(
                list_highlights,
                mode="local",
                item_id=service_media_id,
                isolate_in_worker=True,
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Failed to load Library media highlights for {media_id!r}."
            )
            return []
        return list(highlights) if isinstance(highlights, list) else []

    async def _reload_library_media_highlights(self, media_id: str) -> None:
        """Re-fetch and store highlights after a highlight mutation, then recompose.

        Args:
            media_id: The Library media item id whose highlights changed.
        """
        self._library_media_highlights = await self._fetch_library_media_highlights(
            media_id
        )
        if self.is_mounted:
            self.refresh(recompose=True)

    @on(Button.Pressed, "#library-media-sort")
    def handle_library_media_sort(self, event: Button.Pressed) -> None:
        """Open (or close) the media browse sort chooser's direct-pick strip.

        task-28013: mirrors the type chooser and the Prompts/Notes sort
        choosers -- Sort is one control family across the list canvases. Inert
        while a bulk delete is armed or in flight (task-2853 AC3: nothing may
        drift the list state under an armed confirm).
        """
        event.stop()
        if (
            self._library_media_bulk_delete_in_flight
            or self._library_media_confirming_bulk_delete
        ):
            return
        # Mutually exclusive with the type chooser: only one strip at a time.
        self._library_media_type_choices_visible = False
        self._library_media_sort_choices_visible = (
            not self._library_media_sort_choices_visible
        )
        # task-31235: the chooser is a vertical OptionList (like the type
        # chooser) with the active value pre-highlighted at compose time,
        # so focusing the list is enough. The focus rides the sync's
        # ``then`` hook -- ``call_after_refresh`` has no ordering against
        # a canvas-scoped recompose (see ``_sync_library_canvas``).
        def focus_open_chooser() -> None:
            self._focus_library_control("#library-media-sort-choices")

        def focus_sort_opener() -> None:
            self._focus_library_control("#library-media-sort")

        _sync_library_canvas(
            self,
            "media",
            then=(
                focus_open_chooser
                if self._library_media_sort_choices_visible
                else focus_sort_opener
            ),
        )

    @on(OptionList.OptionSelected, "#library-media-sort-choices")
    def handle_library_media_sort_choice(
        self, event: OptionList.OptionSelected
    ) -> None:
        """Apply the exact sort value carried by one chooser option.

        task-31235: the horizontal strip (task-28013) became a vertical
        OptionList -- it clipped options off-pane at the items pane's real
        width. Picking the already-active sort only closes the chooser --
        no service request. Any other value re-fetches page one under the
        new order.

        Args:
            event: Selection event emitted by the bounded sort chooser.
        """
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        requested = str(getattr(event.option, "choice_value", "") or "")
        self._library_media_sort_choices_visible = False
        clear_closed_chooser_focus(self, "library-media-sort-choices")
        current = self._library_media_browse_controller.mutation_refresh_scope.sort_by
        valid = {value for value, _ in MEDIA_SORT_CHOICES}
        if requested not in valid or requested == current:
            _sync_library_canvas(
                self,
                "media",
                then=lambda: self._focus_library_control("#library-media-sort"),
            )
            return
        self._request_library_media_sort(
            requested, focus_identity="#library-media-sort"
        )

    def _request_library_media_sort(
        self, sort_by: str, *, focus_identity: str | None
    ) -> Any | None:
        """Request page one after changing only the applied Media sort order."""
        self._clear_library_media_selection_for_scope_change()
        applied = self._library_media_browse_controller.mutation_refresh_scope
        return self._request_library_media_browse(
            dataclasses.replace(applied, sort_by=sort_by, page=1),
            focus_identity=focus_identity,
        )

    @on(Button.Pressed, "#library-media-previous")
    def handle_library_media_previous(self, event: Button.Pressed) -> None:
        """Request the previous exact Media page."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        applied = self._library_media_browse_controller.applied_scope
        if (
            applied is None
            or self._library_media_browse_controller.pager.previous_disabled
        ):
            return
        self._request_library_media_page(
            applied.page - 1,
            focus_identity="#library-media-previous",
        )

    @on(Button.Pressed, "#library-media-next")
    def handle_library_media_next(self, event: Button.Pressed) -> None:
        """Request the next exact Media page."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        applied = self._library_media_browse_controller.applied_scope
        if applied is None or self._library_media_browse_controller.pager.next_disabled:
            return
        self._request_library_media_page(
            applied.page + 1,
            focus_identity="#library-media-next",
        )

    @on(Button.Pressed, "#library-media-retry")
    def handle_library_media_retry(self, event: Button.Pressed) -> None:
        """Retry the latest failed Media request."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        self._retry_library_media_browse(
            focus_identity="#library-media-retry",
        )

    def action_library_media_toggle_select_mode(self) -> None:
        """Keyboard "s": enter/exit media select mode (task-28012)."""
        self._toggle_library_media_select_mode()

    @on(Button.Pressed, "#library-media-select-all")
    def handle_library_media_select_all(self, event: Button.Pressed) -> None:
        """Select every media row currently rendered by the canvas."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        rows = self._build_library_media_state().rows
        self._library_media_row_selection.select_all(r.media_id for r in rows)
        _sync_library_canvas(self, "media")

    @on(Button.Pressed, "#library-media-select-clear")
    def handle_library_media_select_clear(self, event: Button.Pressed) -> None:
        """Clear the current media selection without leaving select mode."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        self._library_media_row_selection.clear()
        _sync_library_canvas(self, "media")

    def action_library_media_bulk_delete_cancel(self) -> None:
        """Escape: cancel an ARMED bulk-delete confirmation (task-3020 AC2).

        ``check_action`` gates this to
        ``_library_media_confirming_bulk_delete``, so it only ever fires
        while the confirm row is showing -- parity with the single-item
        viewer confirm's own Escape-cancels behavior
        (``action_library_media_viewer_back``'s ``_library_media_
        confirming_delete`` branch), which already mirrors ITS Cancel
        button the same way. Reuses ``_cancel_library_media_bulk_delete``
        rather than duplicating the Cancel button's body.
        """
        if not self._library_media_bulk_delete_in_flight:
            self._cancel_library_media_bulk_delete()

    def _capture_library_media_trash_return(self) -> _LibraryMediaReturnReceipt:
        return self._capture_library_media_return(
            self._selected_media_id, focus_control="library-media-trash-open"
        )

    def _capture_library_media_return(
        self, stable_id: str | None, *, focus_control: str | None = None
    ) -> _LibraryMediaReturnReceipt:
        """Remember the original list row, scroll and focus destination."""
        scroll_offset: tuple[int, int] | None = None
        try:
            scroll = self.query_one("#library-media-row-scroll", Widget)
        except (NoMatches, QueryError):
            pass
        else:
            scroll_offset = (int(scroll.scroll_x), int(scroll.scroll_y))
        return _LibraryMediaReturnReceipt(
            stable_id=stable_id,
            scroll_offset=scroll_offset,
            content_signature=self._library_media_content_signature(),
            layout_signature=self._library_media_layout_signature(),
            final_focus_policy="control" if focus_control else "row",
            final_focus_identity=focus_control,
        )

    @on(Input.Changed, "#library-media-trash-search")
    def handle_library_media_trash_search_changed(self, event: Input.Changed) -> None:
        """Own the visible draft without applying it to the browse scope."""
        event.stop()
        self._library_media_trash_query_draft = event.value

    @on(Input.Submitted, "#library-media-trash-search")
    def handle_library_media_trash_search_submitted(
        self, event: Input.Submitted
    ) -> None:
        """Request page one for a bounded Trash query draft."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        query = event.value.strip()
        self._library_media_trash_query_draft = event.value
        if len(query) > 200:
            self._library_media_trash_input_error = (
                "Search is limited to 200 characters."
            )
            self._library_media_trash_focus_identity = "#library-media-trash-search"
            self._sync_library_media_trash_state(None)
            return
        try:
            applied = self._library_media_trash_applied_scope()
            scope = MediaTrashScope(
                query=query,
                media_type=applied.media_type,
                page=1,
            )
        except ValueError:
            self._library_media_trash_input_error = "Search contains invalid text."
            self._library_media_trash_focus_identity = "#library-media-trash-search"
            self._sync_library_media_trash_state(None)
            return
        self._library_media_trash_input_error = ""
        self._library_media_trash_browse_controller.request(
            scope,
            origin="search",
            focus_identity="#library-media-trash-search",
        )

    @on(Button.Pressed, "#library-media-trash-type-filter")
    def handle_library_media_trash_type_filter(self, event: Button.Pressed) -> None:
        """Toggle the bounded Trash type chooser owned by Task 5."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        self._library_media_trash_type_choices_visible = (
            not self._library_media_trash_type_choices_visible
        )
        target = (
            "#library-media-trash-type-choices"
            if self._library_media_trash_type_choices_visible
            else "#library-media-trash-type-filter"
        )
        self._library_media_trash_focus_identity = target
        # This focus intent is created by the same real Enter that advanced
        # the global focus generation.  Claim that generation before sync so
        # the opener is not mistaken for a newer intent and restored over the
        # chooser it just opened.
        self._library_media_trash_focus_authority_generation = (
            self._library_notes_focus_intent_generation
        )
        self._sync_library_media_trash_state(None)

    @on(OptionList.OptionSelected, "#library-media-trash-type-choices")
    def handle_library_media_trash_type_choice(
        self, event: OptionList.OptionSelected
    ) -> None:
        """Request page one for one source-provided Trash type."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        requested = getattr(event.option, "choice_value", None)
        if requested is not None and type(requested) is not str:
            return
        controller = self._library_media_trash_browse_controller
        if requested not in (None, *controller.state.types):
            return
        self._library_media_trash_type_choices_visible = False
        self._library_media_trash_input_error = ""
        applied = self._library_media_trash_applied_scope()
        controller.request(
            MediaTrashScope(
                query=applied.query,
                media_type=requested,
                page=1,
            ),
            origin="type",
            focus_identity="#library-media-trash-type-filter",
        )

    def _library_media_trash_applied_scope(self) -> MediaTrashScope:
        """Return only the scope that owns the currently visible Trash page."""
        applied = self._library_media_trash_browse_controller.state.applied_result
        return applied.scope if applied is not None else MediaTrashScope()

    def _request_library_media_trash_page(
        self, page: int, *, focus_identity: str
    ) -> Any | None:
        """Request one page from the complete visible applied Trash scope."""
        if self._library_media_bulk_delete_in_flight:
            return None
        applied = self._library_media_trash_browse_controller.state.applied_result
        if applied is None:
            return None
        self._library_media_trash_input_error = ""
        origin = "previous" if page < applied.scope.page else "next"
        return self._library_media_trash_browse_controller.request(
            applied.scope.with_page(page),
            origin=origin,
            focus_identity=focus_identity,
        )

    @on(Button.Pressed, "#library-media-trash-previous")
    def handle_library_media_trash_previous(self, event: Button.Pressed) -> None:
        """Request the previous page from the visible applied Trash scope."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        controller = self._library_media_trash_browse_controller
        applied = controller.state.applied_result
        if applied is None or controller.pager.previous_disabled:
            return
        self._request_library_media_trash_page(
            applied.scope.page - 1,
            focus_identity="#library-media-trash-previous",
        )

    @on(Button.Pressed, "#library-media-trash-next")
    def handle_library_media_trash_next(self, event: Button.Pressed) -> None:
        """Request the next page from the visible applied Trash scope."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        controller = self._library_media_trash_browse_controller
        applied = controller.state.applied_result
        if applied is None or controller.pager.next_disabled:
            return
        self._request_library_media_trash_page(
            applied.scope.page + 1,
            focus_identity="#library-media-trash-next",
        )

    @on(Button.Pressed, "#library-media-trash-retry")
    def handle_library_media_trash_retry(self, event: Button.Pressed) -> None:
        """Repeat the controller's retained failed Trash target."""
        event.stop()
        if self._library_media_bulk_delete_in_flight:
            return
        self._library_media_trash_input_error = ""
        self._library_media_trash_browse_controller.retry(
            focus_identity="#library-media-trash-retry"
        )

    def action_library_media_trash_back(self) -> None:
        """Escape: leave the Trash view for the media list (task-4025).

        ``check_action`` gates this to the media canvas genuinely showing
        its Trash view, so it only ever fires there.
        """
        controller = self._library_media_trash_browse_controller
        if controller.state.mutation_pending:
            return
        if controller.state.confirmation_target is not None:
            self._cancel_library_media_trash_delete_confirmation()
            return
        if self._library_media_trash_type_choices_visible:
            self._library_media_trash_type_choices_visible = False
            self._library_media_trash_focus_identity = "#library-media-trash-type-filter"
            self._library_media_trash_focus_authority_generation = (
                self._library_notes_focus_intent_generation
            )
            self._sync_library_media_trash_state(None)
            return
        self._exit_library_media_trash()

    def _focus_library_media_trash_entry(self) -> None:
        """Compatibility callback for restore paths; resolve semantic intent."""
        self._focus_library_media_trash_intent()

    def _cancel_library_media_trash_delete_confirmation(self) -> None:
        """Close confirmation and return focus to its permanent-delete opener."""
        self._library_media_trash_focus_identity = "#library-media-trash-delete"
        self._library_media_trash_focus_authority_generation = getattr(
            self, "_library_notes_focus_intent_generation", 0
        )
        self._library_media_trash_browse_controller.cancel_delete_confirmation()

    @on(Button.Pressed, "#library-media-trash-delete-cancel")
    def handle_library_media_trash_delete_cancel(self, event: Button.Pressed) -> None:
        """Cancel permanent deletion without invoking a service."""
        event.stop()
        if self._library_media_trash_browse_controller.state.mutation_pending:
            return
        self._cancel_library_media_trash_delete_confirmation()

    @on(Button.Pressed, "#library-media-open-viewer")
    def handle_library_media_open_viewer(self, event: Button.Pressed) -> None:
        """Open the browse summary's selected media item in the in-Library viewer.

        The browse canvas preview's primary action. Stays entirely inside
        Library and never posts a navigation message -- as the full viewer's
        "Open in Library ▸ Media" action (task-2857) did until TASK-34000.32
        removed it -- hence the "Open in viewer" label (2026-07 UAT relabel).

        Args:
            event: Button press event emitted by the "Open in viewer" action.
        """
        event.stop()
        self._open_library_media_viewer(self._selected_media_id)

    def _open_library_media_viewer(self, media_id: str) -> None:
        """Switch the media canvas to the in-canvas viewer for ``media_id``.

        Shared by media-row presses and the browse summary's "Open in
        viewer" action: resets per-item viewer state, kicks the async
        detail fetch, and recomposes into the viewer's loading line.

        Args:
            media_id: The media item to open; an empty id still switches to
                the viewer without kicking a fetch (mirrors the previous
                row-press behavior for a row missing its ``media_id``).
        """
        media_id = str(media_id or "")
        # TASK-34000.22 fix round 2 (R2-1): every opener of the Reader
        # respects a dirty authoring form at ONE guard each -- this one
        # covers the row press, the browse summary's "Open in viewer", the
        # review-set entry points and the auto-resume. Opening resets both
        # forms below, so it refuses out loud instead.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        if self._library_pending_list_entry_focus:
            self._disarm_library_list_entry_focus()
        self._library_media_viewer_return = None
        if media_id and self._library_media_view == "list" and self.is_mounted:
            self._library_media_viewer_return = self._capture_library_media_return(media_id)
        if media_id:
            self._acknowledge_library_destination_change()
            title = next(
                (
                    row.title
                    for row in self._build_library_media_state().rows
                    if row.media_id == media_id
                ),
                media_id,
            )
            self._select_library_media_reader_row(media_id, title, immediate=True)
        self._library_selected_row_id = LIBRARY_ROW_BROWSE_MEDIA
        self._library_media_view = "viewer"
        # task-14902: an open type strip must not survive the trip through
        # the viewer and reappear (stale) on the way back.
        self._library_media_type_choices_visible = False
        self._library_media_editing = False
        self._library_media_edit_draft = None
        self._library_media_confirming_delete = False
        self._library_media_highlights = []
        self._library_media_editing_analysis = False
        self._library_media_saving_analysis = None  # see the field (N-6)
        self._library_media_analysis_draft = None
        self._close_library_media_find()
        self._library_media_content_mode = "raw"
        self._sync_library_media_viewer_or_recompose()

    async def _open_library_external_media_detail(self, media_id: str) -> None:
        """Open one server detail without selecting or adding a local Items row."""
        # TASK-34000.22 fix round 3: the same one-line refusal as every other
        # Reader opener -- this one clears both forms below too.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        self._cancel_library_media_selection_settlement()
        self._library_media_reader_session = enter_external_detail(
            self._library_media_reader_session, media_id, f"Server media {media_id}"
        )
        self._library_media_detail = None
        self._library_media_composed_detail = None
        self._library_media_highlights = []
        self._library_media_editing = False
        self._library_media_edit_draft = None
        self._library_media_editing_analysis = False
        self._library_media_saving_analysis = None  # see the field (N-6)
        self._library_media_analysis_draft = None
        self._close_library_media_find()
        self._library_media_content_mode = "raw"
        self._library_media_view = "viewer"
        self._library_selected_row_id = LIBRARY_ROW_BROWSE_MEDIA
        await self._apply_library_media_active_surface()
        await self._refresh_library_media_detail(
            media_id,
            request_generation=self._library_media_reader_session.request_generation,
            requested_id=self._library_media_reader_session.loaded_id,
        )

    def _library_media_reader_identity(
        self, media_id: str
    ) -> tuple[str, int | str] | None:
        """Normalize retained legacy ids for the canonical Reader session."""
        backing_id = self._library_media_backing_id(media_id)
        if type(backing_id) is int:
            return f"local:media:{backing_id}", backing_id
        if isinstance(backing_id, str) and backing_id.isdecimal():
            numeric_id = int(backing_id)
            if numeric_id > 0:
                return f"local:media:{numeric_id}", numeric_id
        if media_id.startswith("media-") and media_id[6:].isdecimal():
            backing_id = int(media_id[6:])
            if backing_id > 0:
                return f"local:media:{backing_id}", backing_id
        return None

    def _adopt_library_media_highlight(self, media_state: Any) -> None:
        """Write the list's resolved highlight into the selection -- unless
        the Reader is showing an item the builder found no row for.

        TASK-34000.18: the browse controller syncs once on ``request`` (no
        page yet) and again when the page lands. The first sync built the
        list from zero rows, resolved the highlight to "" and wrote that
        over the selection the open-by-link had just set, so the landing
        page then fell back to row 0 -- the ``▸`` on "team-handbook" beside
        a Reader showing the opened item. Every highlight writer (the
        browse-state sync, ``compose_content``, the canvas sync and
        ``_build_library_media_active_child``) goes through this one seam.
        While the Reader holds the highlight (``_library_media_reader_holds_
        highlight``: the viewer view -- or any view while a Reader form is
        dirty -- AND the ORDER-based ``highlight_held_by_reader`` flag, set at every open/select door and
        released only at the user's scope-change seams), the selection
        keeps naming the Reader's item -- the pending one while a selection
        loads, else the loaded one -- when the page is still loading or
        (owner Q2 (b)) that item is not on this page; the builder paints no
        cue for it. Once the user changes scope after the open (a type
        choice, a typed query, the filter Clear, a sort or page change) or
        in the list view with no dirty form (final review C-1: a dirty
        form keeps the hold in the list view too), the TASK-15457 contract
        stands: the selection follows the canvas, "" included, so a
        filtered-out row is never opened.
        """
        session = self._library_media_reader_session
        held = (
            session.selected_id
            if session.pending_request is not None
            else session.loaded_id
        )
        if (
            media_state.selected_id
            or not held
            or not self._library_media_reader_holds_highlight()
        ):
            self._selected_media_id = media_state.selected_id

    def _library_media_reader_holds_highlight(self) -> bool:
        """Whether the list highlight belongs to the item the Reader holds.

        TASK-34000.18 fix round 2: an ORDER fact. ``highlight_held_by_reader``
        is set when an item is opened or selected for the Reader (open-by-
        link, a row select, the receipt's Open, a restored selection) and
        released only at the user's scope-change seams
        (``_clear_library_media_selection_for_scope_change``), the Reader's
        reset to no selection and the viewer exit. So an open made AFTER a
        filter is the Reader moving on: no row wears the cue for an item
        the page does not show, the selection equals the Reader's item and
        the keys act on it (owner Q2 (b), the brief's Search/RAG route). A
        filter applied AFTER the open is the list moving on: the selection
        follows the canvas to row 0 (TASK-15457, its pin unchanged). The
        scope itself is never read -- round 1's scope-based guess failed
        under any sticky filter -- and the user's filter is never cleared
        by an open. Meaningful while the viewer is the active view -- or,
        final review (2026-10-22, C-1), while an authoring form holds
        unsaved text in ANY view: the TASK-34000.22 "Reader pinned while
        dirty" rule keeps the flag set through a scope change, and in the
        three-pane shell the list view (Trash › "‹ Media") still paints the
        Reader and its form, so the selection must keep naming the pinned
        item there too instead of falling back to row 0 under the form.
        """
        return (
            self._library_media_view == "viewer"
            or bool(self._library_media_editor_dirty())
        ) and bool(self._library_media_highlight_held_by_reader)

    def _library_media_reader_target_id(self) -> str:
        """The item a Reader-scoped action acts on (TASK-34000.18).

        Read later, Move to trash, Edit metadata › Save, the analysis save
        and the highlight writes act on the item the Reader SHOWS
        (``reader_session.loaded_id``), never on the list highlight, which
        can sit on row 0 after an open-by-link -- or, in the three-pane
        shell's list view after Trash › "‹ Media", after a type filter
        (final review C-1; the view is not a condition). See
        ``library_media_reader_state.reader_action_target``.
        """
        return reader_action_target(
            self._library_media_reader_session,
            self._selected_media_id,
        )

    def _library_media_editor_baseline(self) -> tuple[Mapping[str, str], str]:
        """The saved values the two authoring forms are compared against.

        TASK-34000.22: ``edit_fields`` and ``analysis`` of the Reader's
        display state for the loaded detail -- the same memoized state the
        viewer composes from (``_library_media_viewer_state_cached``, one
        build per detail arrival), so the predicate and the painted form
        read one baseline.

        Returns:
            ``(edit_fields, analysis)``; both empty while nothing is loaded.
        """
        detail = (
            self._library_media_detail
            if isinstance(self._library_media_detail, Mapping)
            else None
        )
        state = self._build_library_media_viewer_display_state(detail)
        return state.edit_fields, state.analysis

    def _library_media_editor_dirty(self) -> str:
        """Name the Media authoring form holding unsaved text, or "".

        TASK-34000.22 (ADR-055 Pattern D): the ONE predicate every exit reads
        -- Escape (``action_library_media_viewer_back``), "‹ Back"
        (``_exit_library_media_viewer``), another row (press and keyboard
        walk), a rail row (``_select_library_rail_row_after_source_
        admission``), the nav bar (``flush_pending_work``) and Ctrl+Q
        (``library_pending_work._unsaved_names``) -- and what the footer
        chip, the veto copy and the "Discard changes" label derive from.

        Returns:
            ``"edit"`` while the metadata form is open and its draft differs
            from the saved values, ``"analysis"`` for the analysis form, ""
            when neither is dirty (closed, untouched, or typed back to the
            saved text). The metadata form is named first so copy can name
            one form; the forms are both held only across a tab switch.
        """
        edit_fields, analysis = self._library_media_editor_baseline()
        if self._library_media_editing and media_edit_form_dirty(
            self._library_media_edit_draft, edit_fields
        ):
            return "edit"
        if self._library_media_editing_analysis and media_analysis_dirty(
            self._library_media_analysis_draft, analysis
        ):
            return "analysis"
        return ""

    def _notify_media_editor_dirty_veto(self) -> None:
        """Say which Media form refused the exit, in the prompt veto's shape.

        TASK-34000.22: the copy names the UNSAVED work (ADR-055 Pattern D);
        ``markup=False`` because the sentence is fixed copy next to the
        user's own typed text in the same Reader (TASK-1513's convention).
        Silent when no form is dirty.
        """
        form = self._library_media_editor_dirty()
        if not form:
            return
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(
                LIBRARY_MEDIA_EDIT_DIRTY_VETO_COPY
                if form == "edit"
                else LIBRARY_MEDIA_ANALYSIS_DIRTY_VETO_COPY,
                severity="warning",
                markup=False,
            )
        # Fix round 1 (M-4): the refusal shows the form it is about.
        self._reveal_library_media_dirty_form()

    def _reveal_library_media_dirty_form(self) -> None:
        """Put the dirty authoring form, with its Save and Discard, on screen.

        TASK-34000.22 fix rounds 1 and 2 (M-4, R2-4). The two forms live on
        different Reader tabs (metadata on Info, the analysis on Analysis)
        and both survive a tab switch, so a refusal for the one NOT on
        screen switches the Reader to its tab. And the Reader must be the
        view: a Trash round trip leaves ``view == "list"`` with the form
        still mounted, and below 64 columns the list then fills the stage
        over it -- so a refusal, and the Media rail press that returns to
        the draft, restore the viewer (reclaiming its width exactly as a
        row select does). No-op while no form is dirty.
        """
        form = self._library_media_editor_dirty()
        if not form:
            return
        changed = False
        # Fix round 3 (R3-1): flip ONLY from "list" -- the case R2-4 was for.
        # Never set a view without that view's own enter/exit path: from
        # "trash" the form is mounted beside the Trash list at every width
        # Trash can be entered from, "‹ Media" returns to it, and a bare
        # flip would leave the Trash canvas mounted under a viewer footer
        # with its r/x keys dead and its repaints skipped.
        if self._library_media_view == "list":
            self._library_media_view = "viewer"
            self._restore_library_media_reader_width_on_open()
            changed = True
        target_mode = "info" if form == "edit" else "analysis"
        if self._library_media_reader_session.mode != target_mode:
            self._library_media_reader_session = set_mode(
                self._library_media_reader_session,
                target_mode,  # type: ignore[arg-type]
            )
            changed = True
        if changed:
            self._sync_library_media_viewer_or_recompose()

    def _record_library_media_editor_draft(self, write: Callable[[], None]) -> None:
        """Apply one draft write, then resync only when the dirty state flipped.

        TASK-34000.22: a keystroke writes state (cheap); the viewer sync --
        which re-registers the footer chip and relabels Cancel in place --
        runs only on the clean<->dirty transition, so typing never pays a
        viewer sync per character and never recomposes the field being
        typed in (the drafts are not compose-compare inputs).
        """
        before = self._library_media_editor_dirty()
        write()
        if self._library_media_editor_dirty() != before:
            self._sync_library_media_viewer_or_recompose()

    @on(Input.Changed, "#library-media-edit-title")
    @on(Input.Changed, "#library-media-edit-author")
    @on(Input.Changed, "#library-media-edit-url")
    @on(Input.Changed, "#library-media-edit-keywords")
    def handle_library_media_edit_field_changed(self, event: Input.Changed) -> None:
        """Record a typed metadata value in the draft (TASK-34000.22).

        Args:
            event: Input change event from one of the four edit fields; its
                id names the draft key.
        """
        field = str(event.input.id or "").removeprefix("library-media-edit-")
        if field not in MEDIA_EDIT_FORM_FIELDS or not self._library_media_editing:
            return
        value = event.value

        def write() -> None:
            # A draft dropped by a reader-row change (another item) is
            # re-seeded from THAT item's saved values before the keystroke
            # lands in it, so the compare never crosses items.
            draft = dict(
                self._library_media_edit_draft
                if self._library_media_edit_draft is not None
                else self._library_media_editor_baseline()[0]
            )
            draft[field] = value
            self._library_media_edit_draft = draft

        self._record_library_media_editor_draft(write)

    @on(TextArea.Changed, "#library-media-analysis-edit-text")
    def handle_library_media_analysis_text_changed(
        self, event: TextArea.Changed
    ) -> None:
        """Record the typed analysis in the draft (TASK-34000.22).

        Args:
            event: Text change event from the analysis edit ``TextArea``.
        """
        if not self._library_media_editing_analysis:
            return
        text = event.text_area.text

        def write() -> None:
            self._library_media_analysis_draft = text

        self._record_library_media_editor_draft(write)

    def _navigate_to_media(self, media_id: str | int) -> None:
        """Open the Library media viewer for ``media_id``.

        Thin synchronous seam so the ingest "Open in Library" fallback can
        reuse the same detail viewer path as Search/RAG result open actions
        without duplicating viewer state setup.
        """
        self.run_worker(self._open_library_item_by_id("media", str(media_id)))

    def _pop_library_media_arrival_note(self) -> str:
        note = self._library_media_arrival_note
        self._library_media_arrival_note = ""
        return note

    def _snapshot_library_media_reader_side_effects(self) -> tuple[str, Any]:
        """Capture the reader builder's one-shot side-effect state (TASK-21242).

        ``_build_library_media_reader`` CONSUMES two pieces of state while
        building: it pops the ingest "Matched an existing item" arrival
        note (so the notice is shown exactly once) and marks
        ``_library_media_composed_detail`` (so
        ``_recompose_library_media_detail_if_unrendered`` can tell a
        rendered detail from an unrendered one). A swap that builds the
        reader and then FAILS or is SUPERSEDED discards the widget -- the
        whole-screen fallback recompose rebuilds the reader from scratch,
        but the note is already consumed and the composed marker already
        advanced, so the notice is lost and the detail looks rendered.
        Callers that can discard a freshly built reader snapshot BEFORE
        the build and restore via the twin below on every non-applied
        outcome.
        """
        return (self._library_media_arrival_note, self._library_media_composed_detail)

    def _restore_library_media_reader_side_effects(
        self, snapshot: tuple[str, Any]
    ) -> None:
        """Re-arm the side effects a discarded reader build had consumed.

        The arrival note is restored only while the field is still empty:
        a newer notice set after the snapshot wins. The composed-detail
        marker is restored unconditionally -- the discarded build rendered
        nothing, so whatever the marker said before the build is the
        truthful "has this detail been composed" answer again, and the
        worst case of the restore is one redundant (correct) repaint by
        ``_recompose_library_media_detail_if_unrendered``.
        """
        note, composed = snapshot
        if not self._library_media_arrival_note:
            self._library_media_arrival_note = note
        self._library_media_composed_detail = composed

    @on(Button.Pressed, "#library-media-export")
    def handle_library_media_export(self, event: Button.Pressed) -> None:
        """Open Export scoped to the list's type filter -- on the SCREEN's pump.

        Never awaited here: the open removes the pressing canvas (TASK-34000.4).

        Args:
            event: Press of the media canvas's "Export…" action.
        """
        event.stop()
        scope = ExportScope(kind="media", media_type=self._library_media_type_filter)
        self.call_next(self._open_library_export_canvas, scope)

    @on(Button.Pressed, "#library-media-back")
    def handle_library_media_back(self, event: Button.Pressed) -> None:
        """Return the Library media canvas from the viewer to its list view.

        Args:
            event: Button press event emitted by the "‹ Back to list" action.
        """
        event.stop()
        self._exit_library_media_viewer()

    def _library_media_adjacent_row(
        self, direction: int
    ) -> tuple[str, str] | None:
        """Return the (id, title) of the browse row ``direction`` from the current.

        task-28005: neighbours come from the mounted rows -- they carry
        ``media_id`` in exactly the form ``_selected_media_id`` holds (so no
        id-format mismatch) and sit in browse order (newest first, so
        ``direction=+1`` is the next item DOWN the list, matching Down). No
        neighbour (at a list end, or the current item is off the loaded
        page) returns None.
        """
        rows = list(self.query(".library-media-row"))
        if not rows:
            return None
        selected = str(self._selected_media_id or "")
        index = next(
            (
                i
                for i, row in enumerate(rows)
                if str(getattr(row, "media_id", "") or "") == selected
            ),
            None,
        )
        if index is None:
            return None
        neighbour = index + direction
        if not 0 <= neighbour < len(rows):
            return None
        row = rows[neighbour]
        media_id = str(getattr(row, "media_id", "") or "")
        title = str(getattr(row, "_library_media_title", "") or media_id)
        return (media_id, title)

    def _library_media_item_traversal_active(self) -> bool:
        """True while the Reader is showing a plain item (no sub-state)."""
        return (
            self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            and self._library_media_view == "viewer"
            and not self._library_media_viewer_substate_active()
            and not self._library_media_select_mode
        )

    def action_library_media_next_item(self) -> None:
        """Open the next browse item in the Reader (task-28005)."""
        self._select_library_media_adjacent_item(1)

    def action_library_media_prev_item(self) -> None:
        """Open the previous browse item in the Reader (task-28005)."""
        self._select_library_media_adjacent_item(-1)

    def _hand_the_list_stage_to_the_reader(self) -> None:
        """TASK-38981 review: an item OPENED from the list holding the stage
        (an immediate select: Enter, a click, ``]``/``[``, a review-set walk)
        takes the stage back instead of loading behind it. A focus move's
        preview select is not immediate and keeps the list (browsing)."""
        layout = self._media_state.reader_layout
        if list_holds_the_stage(layout):
            self._media_state.reader_layout = dataclasses.replace(
                layout, priority_pane=None
            )

    def _select_library_media_adjacent_item(self, direction: int) -> None:
        if not self._library_media_item_traversal_active():
            return
        # task-28241: an active review set supersedes the browse-row traversal
        # -- ] / [ walk its pinned cursor over the whole set instead of the
        # mounted (current-page) rows. With no active set, fall through to
        # task-28005's browse-row behavior.
        if self._walk_active_review_set(direction):
            return
        neighbour = self._library_media_adjacent_row(direction)
        if neighbour is None:
            return
        media_id, title = neighbour
        self._select_library_media_reader_row(media_id, title, immediate=True)

    @on(Button.Pressed, "#library-media-review")
    def handle_library_media_review_these(self, event: Button.Pressed) -> None:
        """Pin the WHOLE filtered list as a review set and open it.

        Args:
            event: The "Review these" button press.
        """
        event.stop()
        # TASK-34000.22 fix round 1 (C-1 audit): a review set opens its
        # first item in the Reader -- refused out loud while an authoring
        # form holds unsaved text (the central guard would otherwise drop
        # the open silently and leave a dead button).
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        self.run_worker(
            self._review_these_worker(),
            group="library_review_set",
            exclusive=True,
            exit_on_error=False,
        )

    @on(Button.Pressed, "#library-media-review-selected")
    def handle_library_media_review_selected(self, event: Button.Pressed) -> None:
        """Pin the current Select-mode selection as a review set and open it.

        Args:
            event: The "Review selected" bulk-action button press.
        """
        event.stop()
        if getattr(self, "_library_media_bulk_delete_in_flight", False):
            return
        # TASK-34000.22 fix round 1 (C-1 audit): same refusal as "Review
        # these" -- the set would open its first item in the Reader.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        selection = self._library_media_row_selection
        if not selection.count:
            return
        # TASK-34000.32 (amendment point 4): resolve the basket first, so
        # what is gone is named and dropped instead of silently missing.
        self.run_worker(
            self._review_library_media_basket(selection.ordered_ids),
            group="library_review_set",
            exclusive=True,
            exit_on_error=False,
        )

    @on(Button.Pressed, "#library-media-review-sets")
    def handle_library_media_review_sets(self, event: Button.Pressed) -> None:
        """Open the saved review-set picker (resume / switch / dismiss).

        Args:
            event: The "Sets" toolbar button press.
        """
        event.stop()
        # TASK-34000.22 fix round 1 (C-1 audit): resuming or switching a
        # set from the picker moves the Reader; refused out loud up front
        # rather than opening a picker whose choices would go dead.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        self.run_worker(
            self._review_set_picker_worker(),
            group="library_review_set",
            exclusive=True,
            exit_on_error=False,
        )

    def _focus_library_media_items_pane(self) -> None:
        """Focus the Items pane at its most useful control (task-28004).

        Prefers the loaded/selected item's ROW so the very next Down/Up
        walks the list -- Escape-then-Down is the sequential-review
        gesture (Down moves selection and auto-loads the adjacent item).
        Landing on the "Filter media" Input instead swallowed those
        keystrokes (typed characters fell into the filter, Down was inert
        until a Tab) -- live-verified 2026-09-02. Falls back to the first
        row, then to the filter when the list is empty.
        """
        rows = list(self.query(".library-media-row"))
        if rows:
            target = _media_row_by_id(rows, str(self._selected_media_id or ""))
            self.set_focus(rows[0] if target is None else target)
            return
        self._focus_library_control("#library-media-filter")

    def _library_media_list_surface_active(self, *, require_focus: bool = True) -> bool:
        """Whether the media LIST surface is live, Reader open or not.

        task-31272: with "‹ Back" gone from the three-pane shell,
        ``_library_media_view`` stays ``"viewer"`` for the whole visit, so
        every behaviour keyed on that flag (the ``s`` select gate, the list
        footer set, the type/sort choice strips, the background list
        refresh) would stay off while the Items pane is plainly on screen
        beside the Reader. In that layout the list is live too -- and for
        the KEY-owning behaviours only while the Items region actually
        holds focus, so the Reader keeps its own keys while the Reader is
        where the user is. ``require_focus=False`` asks the
        visibility-only question, for callers with no focus semantics
        (a background refresh of the list the user can see).

        Args:
            require_focus: Whether the Items region must hold focus for
                the three-pane Reader to count.

        Returns:
            True when the media list surface owns this behaviour.
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA:
            return False
        if self._library_media_view == _MEDIA_VIEW_LIST:
            return True
        if self._library_media_view != _MEDIA_VIEW_VIEWER:
            return False
        try:
            shell = self.query_one(
                ".library-media-route", LibraryBrowseReaderShell
            )
        except (NoMatches, QueryError):
            return False
        focused = self.focused
        items_focused = focused is not None and (
            focused is shell.items or shell.items in focused.ancestors
        )
        if items_focused:
            # task-32060: standing ON the list is the list surface, whatever
            # the Reader's exit says. The exit check below used to run first,
            # so in every layout with a real exit (100x30: Library collapsed,
            # Items beside the Reader) "s" was inert from a focused row and
            # the footer dropped its chip -- critique #8, forcing the mouse.
            return True
        if self._library_media_reader_exit_available(shell.effective_layout):
            # Not the three-pane shell: this Reader has a real exit, and
            # "list" is reachable again through it.
            return False
        return not require_focus

    @on(Button.Pressed, "#library-media-edit")
    def handle_library_media_edit(self, event: Button.Pressed) -> None:
        """Enter metadata edit mode for the open Library media viewer.

        Args:
            event: Button press event emitted by the viewer's "Edit" action.
        """
        event.stop()
        self._library_media_reader_session = set_mode(
            self._library_media_reader_session, "info"
        )
        self._library_media_editing = True
        # TASK-34000.22: the draft starts as the saved values, so a
        # mount-time ``Changed`` (Textual may deliver one) is a no-op and
        # ``media_edit_form_dirty`` reads clean until the user types.
        self._library_media_edit_draft = dict(self._library_media_editor_baseline()[0])
        self._sync_library_media_viewer_focusing(_MEDIA_FORM_FIRST_FIELD["edit"])

    @on(Button.Pressed, "#library-media-edit-cancel")
    def handle_library_media_edit_cancel(self, event: Button.Pressed) -> None:
        """Discard in-progress metadata edits and return to the read-only viewer.

        TASK-34000.22 (ADR-055 Pattern D): this press -- labelled "Discard
        changes" while the draft is dirty -- is the ONE deliberate act that
        drops typed metadata; every other exit refuses while it is dirty.

        Args:
            event: Button press event emitted by the edit form's "Cancel" action.
        """
        event.stop()
        self._library_media_editing = False
        self._library_media_edit_draft = None
        self._sync_library_media_viewer_focusing(self._library_media_form_opener("edit"))

    def _patch_local_media_record(
        self,
        media_id: str,
        *,
        title: str,
        author: str,
        url: str,
        keywords: list[str],
    ) -> None:
        """Update the cached media snapshot record after a saved metadata edit.

        The viewer re-fetches its detail from the backend, but the media
        *list* is rendered from ``_local_source_records['media']`` (seeded
        once at load), so without this the list keeps showing the pre-edit
        fields until a full snapshot refresh. Only the record whose id
        matches ``media_id`` is replaced; all others are passed through
        unchanged.

        Args:
            media_id: The edited media item's id.
            title: Saved title value.
            author: Saved author value.
            url: Saved URL value.
            keywords: Saved keywords list.
        """
        self._local_source_records["media"] = tuple(
            dict(record, title=title, author=author, url=url, keywords=list(keywords))
            if self._source_record_id(record) == media_id
            else record
            for record in self._local_source_records.get("media", ())
        )

    @on(Button.Pressed, "#library-media-delete-cancel")
    def handle_library_media_delete_cancel(self, event: Button.Pressed) -> None:
        """Discard the pending delete confirmation and restore the normal action row.

        Args:
            event: Button press event emitted by the confirm affordance's
                "Cancel" action.
        """
        event.stop()
        self._library_media_confirming_delete = False
        self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, "#library-media-highlight-add")
    def handle_library_media_highlight_add(self, event: Button.Pressed) -> None:
        """Read the add-highlight form and hand the write off to a worker.

        Reads the three highlight inputs directly (before any recompose
        removes them) and silently ignores the press when the quote is
        blank -- mirroring how ``handle_library_media_edit_save`` reads its
        form inputs synchronously before deferring to a worker.

        Args:
            event: Button press event emitted by the highlights form's "Add
                highlight" action.
        """
        event.stop()
        media_id = self._library_media_reader_target_id()
        if not media_id:
            return
        try:
            quote = self.query_one("#library-media-highlight-quote", Input).value
            note = self.query_one("#library-media-highlight-note", Input).value
            color = self.query_one("#library-media-highlight-color", Input).value
        except (NoMatches, QueryError):
            return
        # Validate/sanitize each user-entered field at the UI boundary before
        # it reaches the persistence service.
        quote = self._sanitize_media_field(quote, max_length=10000).strip()
        if not quote:
            return
        note = self._sanitize_media_field(note, max_length=10000).strip() or None
        color = self._sanitize_media_field(color, max_length=100).strip() or None
        # Exclusive in its own group so a rapid double-press cancels the first
        # add instead of inserting the same highlight twice (the add write is
        # not idempotent, unlike delete).
        self.run_worker(
            self._add_library_media_highlight(
                media_id,
                quote=quote,
                note=note,
                color=color,
            ),
            exclusive=True,
            group="library_media_highlight_add",
        )

    async def _add_library_media_highlight(
        self,
        media_id: str,
        *,
        quote: str,
        note: str | None,
        color: str | None,
    ) -> None:
        """Create a new reading highlight, then re-fetch the highlights list.

        Guards against a missing ``create_highlight`` service or a failed
        write by logging the failure and surfacing a quiet notice, but
        always re-fetches highlights afterwards so the section never shows a
        stale list.

        Args:
            media_id: The Library media item id to attach the highlight to.
            quote: The highlighted quote text.
            note: Optional note text, or None.
            color: Optional highlight color, or None.
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        create_highlight = getattr(service, "create_highlight", None)
        service_media_id = self._library_media_backing_id(media_id)
        if callable(create_highlight):
            try:
                await self._run_library_service_call(
                    create_highlight,
                    mode="local",
                    item_id=service_media_id,
                    quote=quote,
                    note=note,
                    color=color,
                    isolate_in_worker=True,
                )
            except Exception:
                logger.opt(exception=True).warning(
                    f"Failed to add Library media highlight for {media_id!r}."
                )
                self._notify_library_media_highlight_warning(
                    "Could not add this highlight."
                )
        else:
            self._notify_library_media_highlight_warning("Highlights are unavailable.")
        await self._reload_library_media_highlights(media_id)

    @on(Button.Pressed, ".library-media-highlight-delete")
    def handle_library_media_highlight_delete(self, event: Button.Pressed) -> None:
        """Read the pressed row's highlight id and hand the delete off to a worker.

        Args:
            event: Button press event emitted by a highlight row's delete
                action.
        """
        event.stop()
        media_id = self._library_media_reader_target_id()
        highlight_id = getattr(event.button, "highlight_id", "")
        if not media_id or not highlight_id:
            return
        self.run_worker(self._delete_library_media_highlight(media_id, highlight_id))

    async def _delete_library_media_highlight(
        self, media_id: str, highlight_id: Any
    ) -> None:
        """Delete a reading highlight, then re-fetch the highlights list.

        Guards against a missing ``delete_highlight`` service or a failed
        write by logging the failure and surfacing a quiet notice, but
        always re-fetches highlights afterwards so the section never shows a
        stale list.

        Args:
            media_id: The Library media item id the highlight belongs to.
            highlight_id: The highlight id to delete.
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        delete_highlight = getattr(service, "delete_highlight", None)
        if callable(delete_highlight):
            try:
                await self._run_library_service_call(
                    delete_highlight,
                    mode="local",
                    highlight_id=highlight_id,
                    isolate_in_worker=True,
                )
            except Exception:
                logger.opt(exception=True).warning(
                    f"Failed to delete Library media highlight {highlight_id!r}."
                )
                self._notify_library_media_highlight_warning(
                    "Could not delete this highlight."
                )
        else:
            self._notify_library_media_highlight_warning("Highlights are unavailable.")
        await self._reload_library_media_highlights(media_id)

    def _notify_library_media_highlight_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed highlight mutation.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")

    @on(Input.Submitted, "#library-media-content-search")
    def handle_library_media_content_search_submitted(
        self, event: Input.Submitted
    ) -> None:
        """Set the in-content search query and jump to the first match.

        Submitted (rather than Changed) is used deliberately, so the query
        only takes effect on Enter. The mounted viewer coordinates its focused
        search controls and persistent body without rebuilding the screen.

        Args:
            event: Input submit event emitted by the content search box.
        """
        event.stop()
        # Strip once at the source so the status count, the body highlighting,
        # and prev/next navigation all search the exact same needle.
        submitted = event.value.strip()
        if submitted == self._library_media_content_query:
            # task-28011: re-pressing Enter on the same query walks to the
            # next match (find-bar convention) instead of no-opping.
            self._advance_library_media_content_match(1)
            return
        self._library_media_content_query = submitted
        self._library_media_content_match_index = 0
        matches = self._library_media_content_matches()
        viewer = self._mounted_library_media_viewer()
        if viewer is None:
            return
        try:
            viewer.sync_query_state(
                query=submitted,
                matches=matches,
                match_index=0,
            )
        except (NoMatches, QueryError):
            return
        self.call_after_refresh(self._focus_library_media_content_search_input)
        # Bring the first match into view after Rich text wrapping/layout settles.
        if matches:
            self.call_after_refresh(
                self._scroll_library_media_content_to_line, matches[0]
            )

    def _build_library_media_active_child(self) -> Widget:
        """Build the mounted Items child for the current Media subview.

        Covers all three of the media canvas's views. The "trash" branch is
        not decoration: this builder is the shared source of truth for
        "which media child is current", and before task-21116's review round
        it silently fell through to the LIST canvas for a screen sitting in
        the Trash view -- unlike ``compose_content`` and
        ``_build_library_entry_active_child``, which both checked "trash"
        first. A media-detail worker resolving after the user pressed
        "Trash" therefore mounted the list over the mounted
        ``LibraryMediaTrashCanvas`` while ``_library_media_view`` stayed
        "trash", diverging the DOM from the state and breaking the
        follow-on ``_sync_library_canvas(self, "media-trash")``. The
        route-key supersede guard cannot catch that: the view is INSIDE the
        route key, so the key stays self-consistent.
        """
        if self._library_media_view == "trash":
            trash_state = self._build_library_media_trash_state()
            return LibraryMediaTrashCanvas(
                trash_state,
                **self._library_media_trash_canvas_presentation(),
                id="library-media-trash-canvas",
            )
        media_state = self._build_library_media_state()
        self._adopt_library_media_highlight(media_state)
        return LibraryMediaCanvas(
            media_state,
            actions=self,
            **self._library_media_canvas_presentation(),
            id="library-media-canvas",
        )

    def library_media_link_receipt_block(self, media_id: str) -> str:
        """Why the standing link receipt is withheld for ``media_id``, if it is.

        Fix round 2 (item 4): the Undo handler has to tell a registry it
        cannot read apart from a workspace that genuinely moved -- the
        first gets the registry-unavailable sentence, only the second "no
        longer active".

        Args:
            media_id: The membership id of the item the Reader is showing.

        Returns:
            ``""`` when the receipt stands; ``"no_receipt"``,
            ``"other_item"``, ``"registry_unavailable"`` or
            ``"workspace_inactive"`` otherwise.
        """
        receipt = self._library_media_link_receipt
        if receipt is None:
            return "no_receipt"
        if not media_id or receipt.item_id != media_id:
            return "other_item"
        registry = getattr(self.app_instance, "workspace_registry_service", None)
        if registry is None:
            return "registry_unavailable"
        try:
            active = registry.get_active_workspace()
        except Exception:
            # An unreadable current context cannot authorize a standing Undo.
            return "registry_unavailable"
        if active is None or active.workspace_id != receipt.workspace_id:
            return "workspace_inactive"
        return ""

    def _library_media_visible_link_receipt(self, media_id: str) -> tuple[str, bool]:
        """Project the "Use in Console" link receipt into the Reader (TASK-34000.24).

        The receipt is shown only while its claim holds: the item it names is
        the one the Reader shows AND the workspace it names is still the
        active one (the conversation reader's rule, task-32107 fix rounds 1
        and 2). After a workspace switch or archive the stale line -- and the
        Undo that could only remove a membership of a workspace that is no
        longer active -- is withheld; it reappears untouched if that
        workspace is made active again, and the next press links into the
        NEW active workspace with a fresh receipt.

        Args:
            media_id: The membership id of the item the Reader is showing
                (``LibraryMediaViewerState.media_id``, the same id the
                hand-off payload carries as ``source_id``).

        Returns:
            ``(line, undo_offered)``: the receipt sentence or ``""``, and
            whether "Undo link" renders beside it.
        """
        if self.library_media_link_receipt_block(media_id):
            return "", False
        receipt = self._library_media_link_receipt
        assert receipt is not None  # the block check above covers None
        return receipt.line, receipt.undo_offered

    def _build_library_media_reader(self) -> LibraryMediaViewer:
        """Build the permanent Reader from loaded detail or its empty state."""
        detail = (
            self._library_media_detail
            if isinstance(self._library_media_detail, Mapping)
            else None
        )
        if detail is not None:
            self._library_media_composed_detail = detail
        arrival_note = self._pop_library_media_arrival_note()
        (
            preview_widget,
            preview_status,
            preview_hidden,
            preview_available,
            preview_source,
        ) = self._library_media_image_preview_projection()
        viewer_state = self._build_library_media_viewer_display_state(
            detail, arrival_note=arrival_note
        )
        link_receipt, link_undo_offered = self._library_media_visible_link_receipt(
            viewer_state.media_id
        )
        delete_target_title = self._library_media_delete_target_title(viewer_state)
        viewer = LibraryMediaViewer(
            viewer_state,
            editing=self._library_media_editing,
            edit_draft=self._library_media_edit_draft,
            edit_fields_disabled=_library_media_edit_fields_locked(self),
            confirming_delete=self._library_media_confirming_delete,
            highlights=build_library_media_highlight_rows(
                self._library_media_highlights
            ),
            editing_analysis=self._library_media_editing_analysis,
            analysis_draft=self._library_media_analysis_draft,
            generating_analysis=self._library_media_generating_analysis,
            # Review I1: gated on the tab that renders it -- see the twin
            # gate in ``_sync_library_media_viewer_state``.
            analysis_provider_reason=(
                self._library_media_analysis_provider_reason()
                if self._library_media_reader_session.mode == "analysis"
                else ""
            ),
            content_query=self._library_media_content_query,
            content_match_index=self._library_media_content_match_index,
            content_mode=self._library_media_content_mode,
            find_open=self._library_media_find_open,
            find_focus_pending=self._consume_library_media_find_focus(),
            loading=(
                self._library_media_reader_session.pending_request is not None
                and self._library_media_reader_session.error is None
            ),
            loading_message=(
                self._library_media_reader_session.pending_banner or "Loading media…"
            ),
            error_message=self._library_media_reader_session.error or "",
            reader_mode=self._library_media_reader_session.mode,
            more_open=self._library_media_reader_session.more_open,
            external_detail=self._library_media_reader_session.external_detail,
            console_representation=self._library_media_console_representation(),
            image_preview=preview_widget,
            image_preview_status=preview_status,
            image_preview_hidden=preview_hidden,
            image_preview_available=preview_available,
            image_preview_source=preview_source,
            review_banner=self._active_review_set_banner() or "",
            back_visible=self._library_media_reader_exit_available(),
            # task-31635 (critique #5 item 12): only the EMPTY Reader reads
            # this -- with the list load failed there is nothing to select.
            list_failed=self._library_media_list_unselectable(),
            # task-31635 (critique #5 item 11): the Items pane beside this
            # Reader is the Trash list, so the Reader names the list its own
            # (live) item actually belongs to.
            trash_list_open=self._library_media_view == "trash",
            # TASK-31745: what the speaker-rename legend needs to actually
            # persist a rename (harmless when the state says it cannot).
            media_db=getattr(self.app_instance, "media_db", None),
            speaker_rename_media_id=self._library_media_selected_backing_id(),
            # TASK-34000.24: the "Use in Console" workspace-link receipt and
            # whether its Undo is offered (see the twin read in
            # ``_sync_library_media_viewer_state``).
            link_receipt=link_receipt,
            link_undo_offered=link_undo_offered,
            # TASK-34000.18 AC#3: the trash confirm names the Reader's item.
            delete_target_title=delete_target_title,
            id="library-media-viewer",
        )
        viewer._library_entry_arrival_note = arrival_note
        return viewer

    def _library_media_delete_target_title(self, viewer_state: Any) -> str:
        """The title the trash confirm names (TASK-34000.18 AC#3).

        The loaded detail's title -- what ``#library-media-viewer-title``
        paints, and what an Edit › Save just rewrote -- while the Reader
        holds an item; "" (the "this item" fallback) when it holds none.
        Not ``reader_session.loaded_title``: an open-by-link seeds that
        slot with the bare record id, and an edit never updates it.

        Final review (2026-10-22, C-1): derived from the SAME identity the
        Delete press acts on (``_library_media_reader_target_id``), so the
        confirm names exactly what Delete trashes. The title is the loaded
        detail's, so it is offered only while that target IS the loaded
        item; any other target gets the neutral fallback rather than a
        name that belongs to a different record.
        """
        target = self._library_media_reader_target_id()
        if not target or target != self._library_media_reader_session.loaded_id:
            return ""
        return str(getattr(viewer_state, "title", "") or "")

    def _library_media_image_preview_projection(
        self, *, build_widget: bool = True
    ) -> tuple[Widget | None, str, bool, bool, Any]:
        """Build the current item's ephemeral preview projection.

        task-22208: with ``build_widget=False`` this returns only the cheap
        identity facts (status, hidden, available, source image) and never
        invokes the widget factory -- the sync's unchanged compare reads
        exactly those four fields, so the expensive PIL build must not run
        just to decide nothing changed. The widget slot is None in that
        mode; callers that conclude "changed" call again with the default
        to build (and to surface a build failure through the normal
        failure-status path).

        Args:
            build_widget: Whether to construct the preview widget for the
                visible case.

        Returns:
            (widget, status, hidden, available, source-image) projection.
        """
        session = self._library_media_reader_session
        canonical_id = session.loaded_id or ""
        if (
            not canonical_id
            or session.external_detail
            or not self._library_media_image_preview_capable()
        ):
            return None, "", False, False, None
        image = self._library_media_preview_images.get(canonical_id)
        status = self._library_media_preview_status.get(canonical_id, "")
        hidden = canonical_id in self._library_media_preview_hidden
        if image is None:
            return None, status, False, False, None
        if hidden:
            return None, status, True, True, image
        if not build_widget:
            return None, status, False, True, image
        try:
            factory = self._library_media_preview_factory
            if factory is None:
                from ...Widgets.Library.library_media_image_preview import (
                    build_media_image_widget,
                )

                factory = build_media_image_widget
            config = getattr(self.app_instance, "app_config", {})
            widget = factory(
                image,
                app_config=config if isinstance(config, Mapping) else {},
                box_cols=max(20, min(72, int(self.size.width or 72) - 4)),
                box_lines=18,
            )
            return widget, status, False, True, image
        except Exception:
            logger.opt(exception=True).warning(
                "Failed to render Library media image preview for {}.", canonical_id
            )
            self._library_media_preview_images.pop(canonical_id, None)
            failure = "Image preview failed — showing complete stored text"
            self._library_media_preview_status[canonical_id] = failure
            return None, failure, False, False, None

    def _build_library_media_viewer_display_state(
        self, detail: Mapping[str, Any] | None, *, arrival_note: str = ""
    ):
        """Build display facts and qualify one-off server provenance."""
        session = self._library_media_reader_session
        return self._library_media_viewer_state_cached(
            detail,
            arrival_note=arrival_note,
            backend="server" if session.external_detail else "local",
            canonical_id=(session.loaded_id or "") if session.external_detail else "",
            force_raw=session.external_detail,
        )

    def _sync_library_media_viewer_state(self, viewer: LibraryMediaViewer) -> bool:
        """Re-read every viewer compose input after its mount await.

        task-21116: skips the viewer-scoped recompose when every compose
        input is unchanged from what the mounted viewer already rendered.
        The strict replacement seam re-syncs a freshly built viewer to
        catch state that changed while its mount awaited the message pump
        -- but in the common case nothing changed, and the unconditional
        ``viewer.refresh(recompose=True)`` re-mounted a brand-new
        ``Markdown`` body whose mount re-parses the full document (the
        exact double-parse task-15458 pinned for the open path).
        ``LibraryMediaViewerState`` is a frozen dataclass, so the
        comparison is structural.
        """
        if self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA:
            return False
        detail = (
            self._library_media_detail
            if isinstance(self._library_media_detail, Mapping)
            else None
        )
        viewer_state = self._build_library_media_viewer_display_state(
            detail,
            arrival_note=str(getattr(viewer, "_library_entry_arrival_note", "") or ""),
        )
        highlights = tuple(
            build_library_media_highlight_rows(self._library_media_highlights)
        )
        # task-22208: identity facts only -- the compare below reads status/
        # hidden/available/source, so the PIL preview widget must not be
        # built (and discarded) just to decide nothing changed.
        (
            _,
            preview_status,
            preview_hidden,
            preview_available,
            preview_source,
        ) = self._library_media_image_preview_projection(build_widget=False)
        loading = (
            self._library_media_reader_session.pending_request is not None
            and self._library_media_reader_session.error is None
        )
        loading_message = (
            self._library_media_reader_session.pending_banner or "Loading media…"
        )
        # task-22207: ``loading``/``loading_message`` are deliberately NOT
        # part of this comparison. Every traversal keystroke flips the
        # pending flag before this runs, so including it made the test
        # always fall through to a full viewer recompose -- re-parsing the
        # document being LEFT purely to paint "Loading…". The comparison
        # now covers only real compose identity (display state built from
        # the loaded detail, sub-state flags, highlights, search, mode,
        # preview identity); the loading placeholder is patched in place on
        # the unchanged path via ``viewer.sync_loading_state``.
        # task-22208: identity first -- ``viewer_state`` is memoized per
        # detail arrival (``_library_media_viewer_state_cached``), so on a
        # no-change sync it IS the object the mounted viewer already holds
        # and the O(document) structural compare (which memcmps the whole
        # content string) never runs. The ``==`` fallback stays: identity is
        # inconclusive exactly when a new detail arrived, and a re-fetch
        # with byte-identical values must still compare EQUAL so the
        # document is not rebuilt (pinned by task-22207's alternating-focus
        # probe).
        # task-30045: the review banner is a compose input like any other --
        # without it here, m/walk syncs kept the stale (or absent) banner.
        review_banner = self._active_review_set_banner() or ""
        # task-31272: a compose input like any other -- the layout that
        # decides it changes under resizes and pane toggles, and a viewer
        # attribute missing from this compare silently never updates.
        back_visible = self._library_media_reader_exit_available()
        # task-31635 item 11: a compose input like any other -- the Trash
        # entry recomposes the screen today, but a viewer-scoped sync landing
        # after it must not paint a Reader that has forgotten which list it
        # is standing beside.
        trash_list_open = self._library_media_view == "trash"
        # task-28007 AC#5: a compose input like any other -- resolved once
        # per sync and read by both halves below.
        # Review I1: only ``_compose_analysis`` consumes this, and
        # ``resolve_ingest_analysis_provider`` is not always cheap -- for
        # ``provider = "Anthropic"`` with ``auth_source =
        # "claude_subscription"`` readiness shells out to the macOS keychain
        # behind a 5s TTL, which human-paced Reader gestures would miss on
        # every sync. So it is resolved only on the tab that shows it. The
        # compare stays honest: ``reader_mode`` is itself a compose input,
        # so switching tabs recomposes and picks the reason up.
        analysis_provider_reason = (
            self._library_media_analysis_provider_reason()
            if self._library_media_reader_session.mode == "analysis"
            else ""
        )
        # TASK-34000.24: a compose input like any other -- the receipt's
        # visibility depends on the ACTIVE workspace, which changes under a
        # standing receipt, so it is re-read on every sync (a no-op read
        # while no receipt stands).
        link_receipt, link_undo_offered = self._library_media_visible_link_receipt(
            viewer_state.media_id
        )
        delete_target_title = self._library_media_delete_target_title(viewer_state)
        edit_fields_disabled = _library_media_edit_fields_locked(self)
        unchanged = (
            (viewer.viewer is viewer_state or viewer.viewer == viewer_state)
            and viewer.review_banner == review_banner
            and viewer.link_receipt == link_receipt
            and viewer.link_undo_offered == link_undo_offered
            and viewer.delete_target_title == delete_target_title
            and viewer.back_visible == back_visible
            and viewer.trash_list_open == trash_list_open
            and viewer.editing == self._library_media_editing
            and viewer.edit_fields_disabled == edit_fields_disabled
            and viewer.confirming_delete == self._library_media_confirming_delete
            and tuple(viewer.highlights) == highlights
            and viewer.editing_analysis == self._library_media_editing_analysis
            # Qodo #8 on PR #2601: assigned on the changed path below but
            # never compared here, so a generation that started with nothing
            # else changing took the unchanged path and the Reader kept
            # rendering the PREVIOUS reason -- "No analysis to search yet."
            # while one was generating, plus a stale "○" label and tooltip.
            and viewer.generating_analysis == self._library_media_generating_analysis
            and viewer.analysis_provider_reason == analysis_provider_reason
            and viewer.content_mode == self._library_media_content_mode
            and viewer.error_message == (self._library_media_reader_session.error or "")
            and viewer.reader_mode == self._library_media_reader_session.mode
            and viewer.more_open == self._library_media_reader_session.more_open
            and viewer.external_detail
            == self._library_media_reader_session.external_detail
            and viewer.console_representation
            == self._library_media_console_representation()
            and viewer.image_preview_source is preview_source
            and viewer.image_preview_status == preview_status
            and viewer.image_preview_hidden == preview_hidden
            and viewer.image_preview_available == preview_available
            # TASK-40327: the Find bar (and the query clear that closes it) is
            # patched in place, last so only when nothing else changed: a
            # recompose here re-parsed the whole document for one bar.
            and viewer.sync_find_bar(
                find_open=self._library_media_find_open,
                query=self._library_media_content_query,
                match_index=self._library_media_content_match_index,
                focus=self._library_media_find_focus_pending,
            )
        )
        if unchanged:
            self._consume_library_media_find_focus()
            # Re-anchor the memoized state object so the NEXT no-change sync
            # short-circuits on identity again -- after an identical
            # re-fetch settles (new detail dict, equal values), the mounted
            # viewer would otherwise hold the previous arrival's state
            # object and pay the structural compare on every sync until
            # something actually changed.
            viewer.viewer = viewer_state
            viewer.sync_editor_drafts(
                edit_draft=self._library_media_edit_draft,
                analysis_draft=self._library_media_analysis_draft,
                edit_fields_disabled=edit_fields_disabled,
            )
            viewer.sync_loading_state(loading=loading, message=loading_message)
        else:
            # Something changed, so the viewer recomposes: build the
            # preview widget now (a fresh instance -- a removed widget
            # cannot be remounted; the expensive mosaic renderable inside is
            # memoized by ``build_media_image_widget``). Assign the
            # POST-build projection: a build failure flips the status caches
            # and this keeps the mounted state consistent with them.
            (
                preview_widget,
                preview_status,
                preview_hidden,
                preview_available,
                preview_source,
            ) = self._library_media_image_preview_projection()
            viewer.edit_draft = self._library_media_edit_draft
            viewer.analysis_draft = self._library_media_analysis_draft
            viewer.edit_fields_disabled = edit_fields_disabled
            viewer.viewer = viewer_state
            viewer.sync_editor_drafts(
                edit_draft=self._library_media_edit_draft,
                analysis_draft=self._library_media_analysis_draft,
                edit_fields_disabled=edit_fields_disabled,
            )
            viewer.editing = self._library_media_editing
            viewer.confirming_delete = self._library_media_confirming_delete
            viewer.highlights = highlights
            viewer.editing_analysis = self._library_media_editing_analysis
            viewer.generating_analysis = self._library_media_generating_analysis
            viewer.analysis_provider_reason = analysis_provider_reason
            viewer.content_query = self._library_media_content_query
            viewer.content_match_index = self._library_media_content_match_index
            viewer.content_mode = self._library_media_content_mode
            viewer.find_open = self._library_media_find_open
            viewer.find_focus_pending = self._consume_library_media_find_focus()
            viewer.loading = loading
            viewer.loading_message = loading_message
            viewer.error_message = self._library_media_reader_session.error or ""
            viewer.reader_mode = self._library_media_reader_session.mode
            viewer.more_open = self._library_media_reader_session.more_open
            viewer.external_detail = self._library_media_reader_session.external_detail
            viewer.console_representation = self._library_media_console_representation()
            viewer.image_preview = preview_widget
            viewer.image_preview_status = preview_status
            viewer.image_preview_hidden = preview_hidden
            viewer.image_preview_available = preview_available
            viewer.image_preview_source = preview_source
            viewer.review_banner = review_banner
            viewer.back_visible = back_visible
            viewer.trash_list_open = trash_list_open
            viewer.link_receipt = link_receipt
            viewer.link_undo_offered = link_undo_offered
            viewer.delete_target_title = delete_target_title
            # TASK-31745: the backing id follows the selection like any other
            # compose input (the state's own rename fields are in the compare
            # above, so a stale id here could never outlive them).
            viewer.media_db = getattr(self.app_instance, "media_db", None)
            viewer.speaker_rename_media_id = (
                self._library_media_selected_backing_id()
            )
            # task-31567: this recompose replaces every child, so whatever
            # the user was standing on (the content box, the Find input, an
            # action button) is about to be removed and Textual will pick
            # the shell's first focusable widget -- a pane GRIP. The restore
            # rides the viewer's own post-recompose hook rather than
            # ``screen.call_after_refresh``: this rebuild is driven by the
            # VIEWER's message pump, and the two have no ordering (the same
            # trap ``PostRecomposeCallback`` exists for -- measured: the
            # screen-level callback ran before the new children mounted and
            # the grip still won).
            # ...unless the Find token owns this recompose. It was consumed
            # into ``find_focus_pending`` a few lines above, so the restore's
            # own token guard reads False by the time it runs (review I2);
            # read the viewer's copy here instead. Without this the seam
            # re-focused the pressed Find BUTTON on the way through -- a
            # third focus move, and a foreign ``DescendantFocus``, inside the
            # window the token channel owns.
            if not viewer.find_focus_pending:
                viewer.queue_after_recompose(
                    partial(
                        self._restore_library_media_focus,
                        self._capture_library_media_focus_identity(),
                    )
                )
            viewer.refresh(recompose=True)
        if detail is not None:
            self._library_media_composed_detail = detail
        # task-31950: both tail follow-ups read the viewer's children (the
        # edit Save, the content body's scroller) and the rebuild above runs
        # on the VIEWER's pump, so they ride the viewer's hook rather than
        # the screen's -- the same ordering PR H2 gave the focus follow-ups.
        # On the no-change path nothing was rebuilt and the seam falls back
        # to ``call_after_refresh``, exactly as before.
        self._queue_after_library_media_viewer_recompose(
            self._sync_library_media_viewer_mutation_gate, viewer
        )
        loaded_id = self._library_media_reader_session.loaded_id
        if (
            loaded_id is not None
            and self._library_media_progress_restored_id != loaded_id
        ):
            self._library_media_progress_restored_id = loaded_id
            self._queue_after_library_media_viewer_recompose(
                partial(self._restore_library_media_loaded_progress, loaded_id),
                viewer,
            )
        if loaded_id is not None and self._library_stage_pick_landing == (
            "media",
            str(loaded_id),
        ):
            # TASK-38981: a pick from the list holding the stage lands once
            # the opened item's controls exist.
            self._queue_after_library_media_viewer_recompose(
                partial(
                    self._land_stage_pick,
                    "media",
                    loaded_id,
                    ".library-media-route",
                ),
                viewer,
            )
        return True

    @on(Button.Pressed, "#library-media-reader-retry")
    def handle_library_media_reader_retry(self, event: Button.Pressed) -> None:
        """Retry the current failed Reader request immediately."""
        event.stop()
        session = self._library_media_reader_session
        if session.selected_id is None or session.error is None:
            return
        self._select_library_media_reader_row(
            session.selected_id,
            session.selected_title or session.selected_id,
            immediate=True,
        )

    @on(Button.Pressed, "#library-media-reader-more")
    def handle_library_media_reader_more(self, event: Button.Pressed) -> None:
        """Toggle the transient inline secondary-action region.

        Args:
            event: The More button press. Stopped here so the Reader's own
                toolbar handling never sees it.

        Returns:
            None.
        """
        event.stop()
        session = self._library_media_reader_session
        self._library_media_reader_session = set_more_open(
            session, not session.more_open
        )
        # task-31633 AC#3: the disclosure owns its own focus target -- PR F's
        # restore seam otherwise leaves focus wherever it already was (the
        # Items row that opened the Reader), so More could not be closed
        # again without hunting for it. The shared seam is what orders that
        # target against the viewer's own rebuild.
        self._after_library_media_viewer_sync("#library-media-reader-more")

    @on(Button.Pressed, "#library-media-image-preview-toggle")
    def handle_library_media_image_preview_toggle(self, event: Button.Pressed) -> None:
        """Hide or reveal the loaded item's cached preview for this session."""
        event.stop()
        canonical_id = self._library_media_reader_session.loaded_id
        if not canonical_id or canonical_id not in self._library_media_preview_images:
            return
        if canonical_id in self._library_media_preview_hidden:
            self._library_media_preview_hidden.remove(canonical_id)
        else:
            self._library_media_preview_hidden.add(canonical_id)
        self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, "#library-media-image-preview-retry")
    def handle_library_media_image_preview_retry(self, event: Button.Pressed) -> None:
        """Retry only the loaded item's preview; never reload its detail."""
        event.stop()
        session = self._library_media_reader_session
        detail = self._library_media_detail
        if (
            session.external_detail
            or session.loaded_id is None
            or session.loaded_backing_id is None
            or not isinstance(detail, Mapping)
        ):
            return
        self._schedule_library_media_image_preview(
            request_generation=session.request_generation,
            canonical_id=session.loaded_id,
            backing_id=session.loaded_backing_id,
            detail=detail,
            force=True,
        )
        self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, ".library-media-reader-mode")
    def handle_library_media_reader_mode(self, event: Button.Pressed) -> None:
        """Select one permanent Reader mode without reloading the item.

        Args:
            event: The Reader mode button press; its id names the target mode.
        """
        event.stop()
        button_id = str(event.button.id or "")
        prefix = "library-media-reader-select-"
        if not button_id.startswith(prefix):
            return
        mode = button_id.removeprefix(prefix)
        self._capture_library_media_loaded_progress()
        self._reset_library_media_search_on_mode_change(mode)
        self._library_media_reader_session = set_mode(
            self._library_media_reader_session,
            mode,  # type: ignore[arg-type]
        )
        # The one follow-up here is not a focus move -- the stored reading
        # position is restored against the rebuilt body, and reading it from
        # the OLD children (or after they are detached) is the same race.
        loaded_id = self._library_media_reader_session.loaded_id
        if mode == "read" and loaded_id is not None:
            # task-31954: ONE owner. This used to re-arm the sync tail's
            # arm-once guard (``_library_media_progress_restored_id = None``)
            # as well, so a single Analysis -> Read press restored twice --
            # harmless only while the restore stays an idempotent
            # ``scroll_to``. Claiming the id here instead keeps the tail
            # quiet for this sync and leaves it owning the LOAD path, where
            # the id genuinely changes.
            self._library_media_progress_restored_id = loaded_id
            self._after_library_media_viewer_sync(
                partial(self._restore_library_media_loaded_progress, loaded_id)
            )
        else:
            self._sync_library_media_viewer_or_recompose()

    def _consume_library_media_find_focus(self) -> bool:
        """Return and clear the one-shot Find-gesture focus token (task-31269)."""
        pending = self._library_media_find_focus_pending
        self._library_media_find_focus_pending = False
        return pending

    @on(Button.Pressed, "#library-media-open-original")
    def handle_library_media_open_original(self, event: Button.Pressed) -> None:
        """Open an http(s) original, or reveal a local original file.

        TASK-34000.32 (L-22): a ``file://`` source composed "Open original"
        and then did nothing. The press follows ``media_original_action``;
        one that cannot act says why instead of passing silently.
        """
        event.stop()
        detail = self._library_media_detail
        kind, target, _label = (
            media_original_action(detail)
            if isinstance(detail, Mapping)
            else ("", "", "")
        )
        if kind == "open" and (refusal := media_original_url_refusal(target)):
            # Fix round 1 (m-4): refused with copy, never stripped and opened.
            if (notify := _media_app_notify_fn(self)) is not None:
                notify(refusal, severity="warning")
            return
        if kind == "open":
            # TASK-34937: OS spawn off the UI thread.
            self.run_worker(
                partial(self._open_library_media_original_url, target),
                thread=True,
                exit_on_error=False,
                name="open-link",
            )
            return
        if kind == "reveal":
            with _PENDING_ORIGINAL_REVEALS_LOCK:
                if target in _PENDING_ORIGINAL_REVEALS:
                    return
                _PENDING_ORIGINAL_REVEALS.add(target)
            reveal = threading.Thread(
                target=partial(self._reveal_library_media_original, target),
                name="library-original-reveal",
                daemon=True,
            )
            try:
                reveal.start()
            except Exception:
                with _PENDING_ORIGINAL_REVEALS_LOCK:
                    _PENDING_ORIGINAL_REVEALS.discard(target)
                if (notify := _media_app_notify_fn(self)) is not None:
                    notify("Couldn't open your file manager.", severity="warning")
            return
        if (notify := _media_app_notify_fn(self)) is not None:
            notify("This item has no original to open.", severity="warning")

    def _open_library_media_original_url(self, url: str) -> None:
        """Worker thread: open ``url`` in a browser, or say it could not."""
        try:
            opened = webbrowser.open(url)
        except Exception:
            opened = False
        if not opened and (notify := _media_app_notify_fn(self)) is not None:
            try:
                self.app.call_from_thread(
                    notify, "Couldn't open a web browser.", severity="warning"
                )
            except Exception as exc:  # noqa: BLE001 - nothing to tell after quit
                logger.debug("Library original URL notice: {}", type(exc).__name__)

    def _reveal_library_media_original(self, path: str) -> None:
        """Worker thread: reveal ``path``, or say why not (TASK-34000.32 L-22)."""
        from pathlib import Path

        from ...Utils.file_manager_reveal import (
            REVEAL_FOLDER_INSTEAD_COPY,
            existing_regular_file,
            reveal_in_file_manager,
            reveal_opens_folder_instead,
        )

        message, severity = "", "warning"
        try:
            if not existing_regular_file((path,)):
                message = "The original file is no longer there."
            else:
                try:
                    if not reveal_in_file_manager(Path(path)):
                        message = "Couldn't open your file manager."
                    elif reveal_opens_folder_instead(Path(path)):
                        message = REVEAL_FOLDER_INSTEAD_COPY
                        severity = "information"
                except Exception as exc:
                    logger.warning(
                        "Revealing a Library media original failed: {}",
                        type(exc).__name__,
                    )
                    message = "Couldn't open your file manager."
        finally:
            with _PENDING_ORIGINAL_REVEALS_LOCK:
                _PENDING_ORIGINAL_REVEALS.discard(path)
        if message and (notify := _media_app_notify_fn(self)) is not None:
            try:
                self.app.call_from_thread(notify, message, severity=severity)
            except Exception as exc:  # noqa: BLE001 - nothing to tell after quit
                logger.debug("Library original reveal notice: {}", type(exc).__name__)

    def _library_media_focus_place(self) -> str | Widget | None:
        """Name the focused control (itself if it has no id), or the one parked off."""
        focused = self.focused
        return self._media_state.parked_focus_identity(focused) or (
            f"#{focused.id}" if getattr(focused, "id", None) else focused
        )

    def _library_media_focus_moved(self, asked_from: str | Widget | None) -> bool:
        """Whether a control has taken focus since ``asked_from`` held it."""
        return (
            self._library_media_focus_place() != asked_from
            and self._library_focus_is_held()
        )

    def _capture_library_media_focus_identity(self) -> str | None:
        """Record what holds focus just before a media-path recompose.

        task-31567. Returns an id selector (a media row, ``#library-media-
        viewer-content``, the Find input, a toolbar button, ...) or ``None``
        when nothing focusable-with-an-id owns focus. A pane GRIP is never
        captured, so the restore below can never put focus back on one.

        TASK-34000.32 (L-07): a pending form target wins; see
        ``_library_media_form_focus_selector``.
        """
        focused = self.focused
        widget_id = getattr(focused, "id", None)
        identity = (
            None
            if not widget_id or focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            else self._library_media_focus_place()
        )
        named = self._library_media_form_focus_selector(identity)
        return named if named is not None else identity

    def _restore_library_media_focus(self, previous: str | None) -> None:
        """Put focus back where a media recompose found it (task-31567 AC#1).

        Textual re-picks focus when the widget holding it is recomposed
        away, and the adaptive reader shell's two pane grips are the first
        focusable widgets in it -- so EVERY media recompose that did not
        name its own focus target landed the user on a grip, where Space
        collapses a pane (wave 4 PR B) and the reading position is gone.
        Measured before this seam, at 235x52 and 100x30 alike: a Reader
        recompose from the content or the Find input landed on
        ``library-browse-items-grip``; a receipt repaint or leaving select
        mode from a row landed on ``library-browse-library-grip``.

        An explicit target always WINS -- this only acts when nothing else
        claimed focus:

        * the two one-shot focus CHANNELS (task-31631's armed list-entry
          request and task-31269's Find token) are checked directly,
          because both land their focus in a LATER callback and would
          otherwise be disarmed by a foreign ``set_focus`` here;
        * any other explicit follow-up (PR E's ``focus_identity`` through
          ``_complete_library_media_mutation``, a ``then=`` focus callback)
          has already focused a real widget by the time this runs, which
          the "focus is not a grip" check below detects generically.

        Three choke points reach here, covering every media recompose: the
        ``kind == "media"`` branch of ``_sync_library_canvas`` and
        ``_sync_library_media_viewer_state`` (both canvas-scoped, via
        ``queue_after_recompose``), and -- for any WHOLE-screen
        ``refresh(recompose=True)`` -- ``restore_focus_after_recompose``,
        the shared ``BaseAppScreen`` seam this screen overrides (task-31946
        moved that hop off ``LibraryScreen.refresh`` itself). The last was
        added in the Qodo round: background workers and
        ``_sync_library_canvas``'s own failure fallback both take that bare
        path -- the fallback after CLEARING the follow-up it had queued --
        and left focus at ``None``.

        TASK-34000.32 (L-07): a captured form target
        (``LibraryMediaFormFocusTarget``) is landed by
        ``_land_library_media_form_focus`` instead, so it is not lost to
        the "focus is not a grip" early return below.

        Args:
            previous: Identity captured by
                ``_capture_library_media_focus_identity`` before the
                recompose, or ``None`` to leave focus alone.
        """
        pending = self._media_state.form_focus_target
        if (
            pending is not None
            and pending.owner is not None
            and pending.owner.is_attached
            and pending.owner.has_pending_recompose_callback
            and not self._library_media_focus_moved(pending.asked_from)
        ):
            # TASK-73519: a list restore; the Reader's own, queued, lands it.
            return None
        if (
            pending is not None
            and pending.captured
            and previous == pending.selector
        ):
            self._media_state.form_focus_target = None
            self._land_library_media_form_focus(
                pending.selector,
                fallback=pending.fallback,
                asked_from=pending.asked_from,
            )
            return None
        from .canvas_sync import _restore_library_media_focus

        return _restore_library_media_focus(self, previous, globals())

    def _library_media_form_opener(self, kind: Literal["analysis", "edit"]) -> str:
        """The control that opened ``kind``'s form (TASK-34000.32 L-07, AC#2).

        "Edit metadata" lives in the More strip; when the strip is closed
        at close time, More itself is the way back to it.
        """
        if kind == "analysis":
            return "#library-media-analysis-edit"
        if self._media_state.reader_session.more_open:
            return "#library-media-edit"
        return "#library-media-reader-more"

    def _library_media_form_focus_selector(self, fallback: str | None) -> str | None:
        """The pending form target a capture should return, marked captured.

        A target for another item (the Reader moved on) is dropped, and so is any
        once the user moved focus (TASK-73519). So is one an earlier capture took
        for a viewer no longer mounted (review M1, fix round 1): it was torn down
        before its rebuild, so the restore it queued never ran, and an unrelated
        later rebuild must not land it. A second capture from the same viewer (two
        syncs before one rebuild, whose restore replaces the first) still gets it.

        Args:
            fallback: What the capture would return without the target;
                restored instead if the rebuild does not compose it.
        """
        pending = self._media_state.form_focus_target
        if pending is None:
            return None
        viewer = self._mounted_library_media_viewer()
        if pending.item_id != (self._media_state.reader_session.loaded_id or "") or (
            pending.captured and pending.owner is not None and pending.owner is not viewer
        ) or self._library_media_focus_moved(pending.asked_from):
            self._media_state.form_focus_target = None
            return None
        self._media_state.form_focus_target = dataclasses.replace(
            pending, captured=True, fallback=fallback, owner=viewer
        )
        return pending.selector

    def _sync_library_media_viewer_focusing(self, selector: str) -> None:
        """Sync the viewer and land focus on ``selector`` (TASK-34000.32 L-07).

        A form's open, Cancel or Save removes the control that held focus;
        the sync's own restore would land the first Items row, where typed
        letters ran list commands. The named target is captured by that
        restore and landed directly, so focus never passes through a row.
        If no rebuild captured it, it is cleared here: nothing would land
        it, and it must never wait for an unrelated later restore.

        Args:
            selector: The form's first field, or the button that opened it.
        """
        self._media_state.form_focus_target = LibraryMediaFormFocusTarget(
            item_id=self._media_state.reader_session.loaded_id or "",
            selector=selector,
            # A parked grip is nobody's choice; a click on it from here on is.
            asked_from=self._library_media_focus_place()
            if self._library_focus_is_held()
            else None,
        )
        try:
            self._sync_library_media_viewer_or_recompose()
        finally:
            pending = self._media_state.form_focus_target
            if pending is not None and not pending.captured:
                self._media_state.form_focus_target = None

    def _library_media_form_holds_focus(self, kind: Literal["analysis", "edit"]) -> bool:
        """Whether focus is still ``kind``'s form's: inside that form's own
        container, or parked (a pane grip, or nowhere) with no Reader rebuild
        in flight.

        Review I1 (fix round 1): any other control -- including the other
        form, a Reader tab, More or the document body -- is one the user
        moved to while the write ran, and a late Save must leave it there.
        Focus can only be inside the saved form while that form is still
        composed; after a Reader tab switch it is not, focus sits on another
        control, and the container test is False, as it should be. Focus
        parked while a rebuild is in flight is that rebuild's to restore --
        measured: a More press handled as the write landed had parked focus
        on a grip with More's own follow-up still queued.
        """
        focused = self.focused
        if (
            focused is None
            or not focused.is_attached
            or focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
        ):
            viewer = self._mounted_library_media_viewer()
            return viewer is None or not (
                getattr(viewer, "_recompose_required", False)
                or viewer.has_pending_recompose_callback
            )
        container = _MEDIA_FORM_CONTAINER[kind]
        return any(node.id == container for node in focused.ancestors_with_self)

    def _return_library_media_form_focus_after_save(
        self, kind: Literal["analysis", "edit"], item_id: str
    ) -> None:
        """After a Save's re-fetch, rebuild on the saved detail and land the opener.

        TASK-34000.32 (L-07, AC#2; pre-flight P3). The re-fetch's own
        rebuild is deferred (``call_next``) and would land the first Items
        row. This synchronous sync IS that rebuild: the deferred one then
        finds the detail already composed and skips (task-15458's identity
        guard), so no target outlives this call. Skipped when the user
        moved focus out of the saved form while the write ran (anywhere:
        the rail, another Reader control, the other form), or the Reader
        moved to another item or left the viewer meanwhile.

        Args:
            kind: The form that was saved.
            item_id: The item the Save wrote -- the Reader's item when the
                Save started, so a Reader that moved during the write skips.
        """
        session = self._media_state.reader_session
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._media_state.view != "viewer"
            or (session.loaded_id or "") != item_id
            or not isinstance(self._media_state.detail, Mapping)
            or not self._library_media_form_holds_focus(kind)
        ):
            return
        self._sync_library_media_viewer_focusing(self._library_media_form_opener(kind))

    def _land_library_media_form_focus(
        self, selector: str, *, fallback: str | None, asked_from: str | Widget | None
    ) -> None:
        """Focus a form's named target after the Reader rebuild (L-07).

        The target wins over wherever Textual parked focus when the rebuild
        removed the control. It loses to a control that took focus while the
        rebuild ran (TASK-73519: a click on the search box right after Save lost
        focus to "Edit metadata"), and to the two one-shot channels (an armed
        list entry, the Find token). A target the rebuild did not compose falls
        back to the generic restore of what the capture would have returned.

        Args:
            selector: The control to focus.
            fallback: The identity the generic restore lands instead.
            asked_from: What the user had chosen when it was asked for.
        """
        if (
            self._library_pending_list_entry_focus
            or self._library_media_find_focus_pending
            or self._library_media_focus_moved(asked_from)
        ):
            return
        try:
            target = self.query_one(selector, Widget)
        except (NoMatches, QueryError):
            target = None
        if target is None or not target.focusable:
            from .canvas_sync import _restore_library_media_focus

            _restore_library_media_focus(self, fallback, globals())
            return
        if target is self.focused:
            return
        self._library_notes_programmatic_focus_target = target
        try:
            self.set_focus(target)
        finally:
            if (
                self.focused is not target
                and self._library_notes_programmatic_focus_target is target
            ):
                self._library_notes_programmatic_focus_target = None

    def _land_library_media_emptied_page(
        self, *, is_current: Callable[[], bool] | None = None
    ) -> None:
        """Land focus a Reader reset stranded on the emptied page (TASK-40293).

        Called after the reset requests or completes results recomposition.
        Focus the user holds outside Media's own panes (the rail search box,
        the nav bar) is left alone. Focus in the Items or Reader pane, on a
        pane grip (Textual parks it there after a prune) or nowhere lands on
        the page's recovery action after the recompose. No list-entry arm:
        Textual's queued grip focus event revoked one. One attempt, no retry:
        a later one could override a user's move or a route switch.
        An optional caller predicate rechecks ownership at the final write.
        """

        def stranded(widget: Widget | None) -> bool:
            if widget is None or not widget.is_attached:
                return True
            if widget.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS):
                return True
            ids = {node.id for node in widget.ancestors_with_self}
            return LIBRARY_BROWSE_READER_SHELL_ID in ids and "library-rail" not in ids

        def owns_focus() -> bool:
            return self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA and (
                stranded(self.focused)
            )

        def land() -> None:
            if (
                not self._screen.is_attached
                or not owns_focus()
                or (is_current is not None and not is_current())
            ):
                return
            target = self._library_media_empty_list_fallback_target()
            if (
                target is not None
                and not getattr(target, "_pruning", False)
                and target in self._screen.focus_chain
            ):
                self.set_focus(target)

        if owns_focus():
            self.call_after_refresh(land)

    def _sync_library_media_viewer_or_recompose(self) -> None:
        """Viewer-scoped recompose for an in-viewer sub-state flip.

        task-21116: Escape's edit/delete-confirm/analysis Cancel branches
        flip one viewer flag; only the mounted ``LibraryMediaViewer``'s
        children change, so route the rebuild through the viewer itself
        instead of tearing down the whole screen. TASK-22228 (item 6)
        finished the conversion: the six BUTTON presses that make the same
        three flips (Edit metadata / Cancel, Move to trash / Cancel, Edit
        analysis / Cancel) were still whole-screen recomposes -- the same
        gesture through a different control paid the nav-bar + footer +
        rail + canvas teardown that Escape had already stopped paying.
        Mirrors
        ``_sync_library_canvas``'s mouse-capture release -- this path
        bypasses ``BaseAppScreen.refresh`` and its guard, and the viewer
        mounts ``Input``/``TextArea`` children whose removal mid-capture
        would otherwise strand ``App.mouse_captured`` on a dead widget.
        Any failure (viewer unmounted because a transition raced) falls
        back to the legacy whole-screen recompose.
        """
        if self.is_running:
            try:
                self.app.capture_mouse(None)
            except Exception:
                logger.debug(
                    "Mouse-capture release before media viewer sync skipped.",
                    exc_info=True,
                )
        # The retired whole-screen recompose re-ran ``compose_content``,
        # which re-registers the footer shortcut set on every pass. This
        # seam does not, and the set genuinely differs across the flip the
        # caller just made: ``_library_route_shortcuts_for_current_state``
        # branches on ``_library_media_viewer_substate_active()``, so
        # without this the footer kept advertising the sub-state's "back a
        # step" after Escape had already returned to the plain viewer,
        # where Escape means "back to list" (review round, M2). Registered
        # here rather than in each of Escape's three branches so no future
        # sub-state can be added without it.
        self._register_footer_shortcuts()
        # task-31567: the viewer-scoped branch queues its own restore from
        # inside ``_sync_library_media_viewer_state`` (it alone knows whether
        # a recompose actually happens). The whole-screen fallback needs
        # nothing here -- ``LibraryScreen.refresh`` captures and restores
        # around every screen recompose (Qodo round).
        self._sync_library_media_surfaces_or_recompose()

    def _sync_library_media_viewer_mutation_gate(self) -> None:
        """Disable a still-mounted edit Save while its write is unsettled."""
        try:
            save = self.query_one("#library-media-edit-save", Button)
        except (NoMatches, QueryError):
            return
        if self._library_media_bulk_delete_in_flight:
            save.label = library_disabled_action_label("Save", True)
            save.disabled = True
            save.tooltip = "Media change in progress."

    def _mounted_library_media_viewer(self) -> LibraryMediaViewer | None:
        """Return the mounted media viewer, or ``None`` during teardown."""
        try:
            return self.query_one("#library-media-viewer", LibraryMediaViewer)
        except (NoMatches, QueryError):
            return None

    def _focus_library_media_content_search_input(
        self, *, _retries: int = 4
    ) -> None:
        """Focus the mounted content search box after controls synchronize.

        task-31237: the input now MOUNTS during the viewer's recompose
        (the bar is collapsed until Find opens it), and screen-level
        ``call_after_refresh`` callbacks can flush before the widget-level
        recompose lands its children -- a short bounded re-defer chain
        covers the mount latency instead of silently losing the focus.
        """
        try:
            self.query_one("#library-media-content-search", Input).focus()
        except (NoMatches, QueryError):
            if _retries > 0:
                self.call_after_refresh(
                    partial(
                        self._focus_library_media_content_search_input,
                        _retries=_retries - 1,
                    )
                )

    @on(Button.Pressed, "#library-media-content-mode-rendered")
    async def handle_library_media_content_mode_rendered(
        self, event: Button.Pressed
    ) -> None:
        """Switch the open media item's Content section to the Rendered (Markdown) view.

        Args:
            event: Button press event emitted by the toggle strip's
                "Rendered" action.
        """
        event.stop()
        await self._set_library_media_content_mode("rendered")

    @on(Button.Pressed, "#library-media-content-mode-raw")
    async def handle_library_media_content_mode_raw(
        self, event: Button.Pressed
    ) -> None:
        """Switch the open media item's Content section to the Raw text view.

        Args:
            event: Button press event emitted by the toggle strip's "Raw"
                action.
        """
        event.stop()
        await self._set_library_media_content_mode("raw")

    async def _set_library_media_content_mode(self, mode: str) -> None:
        """Shared Rendered/Raw toggle: no-op when already in ``mode``.

        The persistent body lazily mounts each view once; no media write is
        involved because the viewer has no editable body while browsing.

        Args:
            mode: ``"rendered"`` or ``"raw"``.
        """
        if (
            self._library_media_view != "viewer"
            or self._library_media_content_mode == mode
        ):
            return
        self._library_media_content_mode = mode
        viewer = self._mounted_library_media_viewer()
        if viewer is None:
            return
        try:
            await viewer.sync_mode(mode)
        except (NoMatches, QueryError):
            return

    @on(Button.Pressed, "#library-media-content-search-next")
    def handle_library_media_content_search_next(self, event: Button.Pressed) -> None:
        """Advance to the next in-content search match and scroll it into view.

        Args:
            event: Button press event emitted by the "Next" search action.
        """
        event.stop()
        self._advance_library_media_content_match(1)

    @on(Button.Pressed, "#library-media-content-search-prev")
    def handle_library_media_content_search_prev(self, event: Button.Pressed) -> None:
        """Return to the previous in-content search match and scroll it into view.

        Args:
            event: Button press event emitted by the "Prev" search action.
        """
        event.stop()
        self._advance_library_media_content_match(-1)

    def _advance_library_media_content_match(self, step: int) -> None:
        """Move the current content-search match index and scroll to it.

        No-ops when there is no open item or the query has no matches
        (the status line already reads "No matches" in that case).

        Args:
            step: ``1`` to move to the next match, ``-1`` for the previous
                one; wraps around the match count either direction.
        """
        matches = self._library_media_content_matches()
        if not matches:
            return
        self._library_media_content_match_index = (
            self._library_media_content_match_index + step
        ) % len(matches)
        line_index = matches[self._library_media_content_match_index]
        viewer = self._mounted_library_media_viewer()
        if viewer is None:
            return
        try:
            viewer.sync_match_index(
                matches=matches,
                match_index=self._library_media_content_match_index,
            )
        except (NoMatches, QueryError):
            return
        self.call_after_refresh(self._scroll_library_media_content_to_line, line_index)

    def _scroll_library_media_content_to_line(self, line_index: int) -> None:
        """Scroll the content region so the given source line is visible.

        When Raw is the ACTIVE mode, ``line_index`` (a SOURCE line index)
        is mapped to its virtual row through the Raw view's wrap index --
        scrolling to the source-line index directly, as if it were already
        a screen row, drifts once any line wraps. Otherwise (Rendered mode)
        this falls back to scrolling the active scroller's Y axis by that
        index directly.

        Gated on ``body.active_mode`` rather than ``body.raw_view is not
        None``: the latter is a LIFETIME accessor -- once Raw has been
        mounted once it stays mounted (and non-``None``) for the rest of
        the body's life -- so it kept routing scroll requests to the Raw
        view even after the user had switched back to Rendered, silently
        scrolling a hidden widget while the visible one never moved.

        Args:
            line_index: 0-based line index within the content text to
                reveal.
        """
        try:
            body = self.query_one(
                "#library-media-viewer-content", LibraryMediaContentBody
            )
        except (NoMatches, QueryError):
            return
        raw_view = body.raw_view
        if body.active_mode == "raw" and raw_view is not None:
            raw_view.scroll_to_source_line(line_index)
            return
        body.scroller.scroll_to(y=line_index, animate=False)

    @on(Button.Pressed, "#library-media-read-later")
    def handle_library_media_read_later(self, event: Button.Pressed) -> None:
        """Toggle the open media item's read-it-later state via a worker.

        Reads the currently known saved state from ``_library_media_detail``
        (already reflecting ``is_read_it_later`` from the last fetch) to
        decide whether to save or remove, mirroring how
        ``handle_library_media_delete_confirm`` reads state synchronously
        before deferring to a worker.

        Args:
            event: Button press event emitted by the viewer's "Read it
                later" / "Remove from read-it-later" action.
        """
        event.stop()
        self._start_library_media_read_later_toggle()

    def _start_library_media_read_later_toggle(self) -> None:
        """Kick the read-it-later toggle worker for the open item (task-28027).

        Shared by the "Read later" button and the ``l`` accelerator so both
        read the last-fetched saved state and dispatch the same worker.
        """
        media_id = self._library_media_reader_target_id()
        if not media_id:
            return
        detail = (
            self._library_media_detail
            if isinstance(self._library_media_detail, Mapping)
            else {}
        )
        currently_saved = bool(detail.get("is_read_it_later"))
        self.run_worker(
            self._toggle_library_media_read_later(
                media_id, currently_saved=currently_saved
            ),
            name="library_media_read_later_toggle",
        )

    async def _toggle_library_media_read_later(
        self, media_id: str, *, currently_saved: bool
    ) -> None:
        """Save or remove the read-it-later state, then re-fetch detail.

        Guards against a missing ``save_to_read_it_later``/
        ``remove_from_read_it_later`` service or a failed write by logging
        the failure and surfacing a quiet notice, but always re-fetches
        detail afterwards so the button's label never shows a stale state.

        TASK-34000.36 L-34: a successful save then says where the item went
        (Media ▸ Sets ▸ "Review read-later (N)"); a removal stays quiet.

        Args:
            media_id: The Library media item id to toggle.
            currently_saved: Whether the item is currently saved for
                read-it-later (determines whether to save or remove).
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        method_name = (
            "remove_from_read_it_later" if currently_saved else "save_to_read_it_later"
        )
        method = getattr(service, method_name, None)
        service_media_id = self._library_media_backing_id(media_id)
        saved_now = False
        if callable(method):
            try:
                await self._run_library_service_call(
                    method,
                    mode="local",
                    media_id=service_media_id,
                    isolate_in_worker=True,
                )
                saved_now = not currently_saved
            except Exception:
                logger.opt(exception=True).warning(
                    f"Failed to toggle Library media read-it-later state for {media_id!r}.",
                )
                self._notify_library_media_read_later_warning(
                    "Could not update read-it-later status."
                )
        else:
            self._notify_library_media_read_later_warning(
                "Read-it-later is unavailable."
            )
        await self._refresh_library_media_detail(media_id)
        if not saved_now:
            return
        from tldw_chatbook.Library.review_set_state import read_later_saved_notice

        count = await self._library_read_later_count()
        # Ruling R4: 0 right after a successful save means the counter reads
        # another store (a test double), so the notice drops the number.
        if count == 0:
            count = None
        # The app's own ``notify`` (TASK-36942.4: a typed attribute, never a
        # by-name lookup).
        self.app_instance.notify(read_later_saved_notice(count), markup=False)

    def _notify_library_media_read_later_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed read-it-later toggle.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")

    async def _library_read_later_count(self) -> int | None:
        """Count the items saved for later, with the counter Home uses.

        TASK-34000.36 L-34: Read later's confirmation and the Sets picker's
        "Review read-later (N)" both read this one counter
        (``MediaDatabase.count_read_it_later_media``, which leaves trashed
        and deleted items out), so the two numbers cannot disagree.

        Returns:
            The count, or ``None`` when no counter is available or it failed.
        """
        # ``media_db`` is a typed attribute of the app (``None`` until the
        # Media DB opens), so it is read directly (TASK-36942.4).
        counter = getattr(
            self.app_instance.media_db, "count_read_it_later_media", None
        )
        if not callable(counter):
            return None
        try:
            return int(
                await self._run_library_service_call(counter, isolate_in_worker=True)
            )
        except Exception:
            logger.opt(exception=True).debug("Library read-it-later count failed.")
            return None

    @on(Button.Pressed, "#library-media-analysis-edit")
    def handle_library_media_analysis_edit(self, event: Button.Pressed) -> None:
        """Enter analysis edit mode for the open Library media viewer.

        Args:
            event: Button press event emitted by the analysis section's
                "Edit analysis" action.
        """
        event.stop()
        self._library_media_editing_analysis = True
        # TASK-34000.22: seeded from the displayed analysis -- see the
        # metadata twin in ``handle_library_media_edit``.
        self._library_media_analysis_draft = self._library_media_editor_baseline()[1]
        self._sync_library_media_viewer_focusing(_MEDIA_FORM_FIRST_FIELD["analysis"])

    @on(Button.Pressed, "#library-media-analysis-cancel")
    def handle_library_media_analysis_cancel(self, event: Button.Pressed) -> None:
        """Discard in-progress analysis edits and return to the read-only view.

        TASK-34000.22 (ADR-055 Pattern D): "Discard changes" while dirty --
        the one deliberate drop; see ``handle_library_media_edit_cancel``.

        Args:
            event: Button press event emitted by the analysis edit form's
                "Cancel" action.
        """
        event.stop()
        self._library_media_editing_analysis = False
        self._library_media_saving_analysis = None  # see the field (N-6)
        self._library_media_analysis_draft = None
        self._sync_library_media_viewer_focusing(
            self._library_media_form_opener("analysis")
        )

    @on(Button.Pressed, "#library-media-analysis-save")
    def handle_library_media_analysis_save(self, event: Button.Pressed) -> None:
        """Read the analysis edit TextArea and hand the write off to a worker.

        Reads the edited analysis text directly (before any recompose
        removes the TextArea) and the current document content from the
        loaded detail -- ``save_analysis_version`` requires both, since it
        creates a new ``DocumentVersions`` row carrying the (unchanged)
        content alongside the edited analysis. Mirrors how
        ``handle_library_media_edit_save`` reads its form inputs
        synchronously before deferring to a worker.

        Args:
            event: Button press event emitted by the analysis edit form's
                "Save" action.
        """
        event.stop()
        self._save_library_media_analysis_from_form()

    def _save_library_media_analysis_from_form(self) -> None:
        """The analysis form's Save, event-free: the press and Ctrl+S share it
        (TASK-34000.40 N-33; TASK-34000.22 AC#7). One save at a time (review
        I-3): a second press while one is in flight writes nothing and says
        so on the form."""
        if self._library_media_saving_analysis:
            viewer = self._mounted_library_media_viewer()
            if viewer is not None:
                viewer.show_form_status(
                    "analysis", LIBRARY_MEDIA_ANALYSIS_ALREADY_SAVING_COPY
                )
            return
        media_id = self._library_media_reader_target_id()
        if not media_id:
            self._library_media_editing_analysis = False
            self._library_media_analysis_draft = None
            self.refresh(recompose=True)
            return
        try:
            analysis_content = self.query_one(
                "#library-media-analysis-edit-text", TextArea
            ).text
        except (NoMatches, QueryError):
            self._library_media_editing_analysis = False
            self._library_media_analysis_draft = None
            self.refresh(recompose=True)
            return
        # Validate/sanitize the user-entered analysis at the UI boundary
        # before it reaches the persistence service.
        analysis_content = self._sanitize_media_field(
            analysis_content, max_length=100000
        )
        detail = (
            self._library_media_detail
            if isinstance(self._library_media_detail, Mapping)
            else {}
        )
        content = str(detail.get("content") or "")
        token = object()  # this save's own claim on the guard (review R2 N2-2)
        self._library_media_saving_analysis = token
        self._register_footer_shortcuts()
        work = self._run_library_media_analysis_form_save(
            media_id, content=content, analysis_content=analysis_content, token=token
        )
        try:
            self.run_worker(work)
        except BaseException:
            # Never strand the guard on a worker that could not be scheduled.
            work.close()
            if self._library_media_saving_analysis is token:
                self._library_media_saving_analysis = None
            raise

    async def _run_library_media_analysis_form_save(
        self, media_id: str, *, content: str, analysis_content: str, token: object
    ) -> None:
        """Run the form's save, releasing its in-flight guard on every path --
        but only while the guard still holds THIS save's ``token``: a reset
        may have cleared it and a newer save taken it (review R2 N2-2)."""
        try:
            await self._save_library_media_analysis(
                media_id, content=content, analysis_content=analysis_content
            )
        finally:
            if self._library_media_saving_analysis is token:
                self._library_media_saving_analysis = None
            self._register_footer_shortcuts()

    async def _fetch_library_media_analysis_detail(
        self, media_id: str, *, include_content: bool
    ) -> Mapping[str, Any] | None:
        """Fetch one item's detail off the event loop for the bulk run.

        Deliberately NOT ``_refresh_library_media_detail``: that one owns
        the Reader's session state, and a bulk run must not move the
        Reader's selection forty times.

        Args:
            media_id: The canonical media id.
            include_content: Whether the document body is needed (the
                analyzed/not-analyzed pass does not need it).

        Returns:
            The detail mapping, or None when the service is unavailable or
            returned something else.
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        get_media_item = getattr(service, "get_media_item", None)
        if not callable(get_media_item):
            return None
        detail = await self._run_library_service_call(
            get_media_item,
            mode="local",
            media_id=self._library_media_backing_id(media_id),
            include_content=include_content,
            include_versions=True,
            isolate_in_worker=True,
        )
        return detail if isinstance(detail, Mapping) else None

    async def _annotate_library_media_original_file(
        self, detail: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Attach the reveal fact a present ``file://`` original earns (L-22).

        TASK-34000.32 (ruling R6): the check is a ``stat``, so it runs off
        the event loop (a dead network mount can block for seconds), once
        per detail arrival. The pure viewer state reads the two keys this
        attaches; nothing else does.

        Fix round 1: the stored source is validated as stored, never a
        sanitized copy (I-3: ``_safe_text`` deleted a NUL, ``<`` and ``>``
        and so named a different file). The probe is bounded (I-2): past
        ``_MEDIA_ORIGINAL_PROBE_TIMEOUT_S``, or on any error, the item shows
        with no reveal action. Fix round 2 (N-1): the probe runs on its own
        daemon thread (``_probe_original_file``), never the shared default
        executor, and a reopen joins a probe that still hangs.

        Args:
            detail: A local detail mapping, as the service returned it.

        Returns:
            ``detail`` unchanged, or a copy carrying the reveal path and the
            host's label.
        """
        candidates = media_original_file_candidates(str(detail.get("url") or ""))
        if not candidates:
            return detail
        # Imported here (ADR-097): no new pre-imported module.
        from ...Utils.file_manager_reveal import (
            existing_regular_file,
            file_manager_reveal_label,
        )

        def resolve() -> tuple[str, str]:
            path = existing_regular_file(candidates)
            return (path, file_manager_reveal_label() if path else "")

        try:
            path, label = await asyncio.wait_for(
                asyncio.wrap_future(_probe_original_file(candidates, resolve)),
                timeout=_MEDIA_ORIGINAL_PROBE_TIMEOUT_S,
            )
        except Exception:
            # Fail closed (no button); never fail the detail load itself.
            return detail
        if not path or not label:
            return detail
        return {
            **detail,
            MEDIA_ORIGINAL_REVEAL_PATH_KEY: path,
            MEDIA_ORIGINAL_REVEAL_LABEL_KEY: label,
        }

    @on(Button.Pressed, "#library-media-use-in-chat")
    def use_media_in_chat(self, event: Button.Pressed) -> None:
        """Handle the media viewer's "Use in Console" action.

        Args:
            event: Button press event emitted by the viewer's "Use in Console" action.
        """
        event.stop()
        self._open_selected_media_handoff()

    # -- TASK-36952.3.1 movers (19), byte-for-byte, original file order --
    def _exit_library_media_viewer(self) -> None:
        """Shared Back exit: return the media canvas from viewer to list.

        Shared by the "‹ Back to list" button and the viewer's Escape
        binding (``action_library_media_viewer_back``, task-2856 AC2) so
        both exits run the identical reset sequence -- one seam, not a
        parallel key-driven path that could drift from the button's. Runs
        regardless of the viewer's confirming-delete sub-state, mirroring
        the "‹ Back to list" button itself, which renders (and is
        reachable) in every sub-state -- except (TASK-34000.22, ADR-055
        Pattern D) that an authoring form holding unsaved text refuses it,
        out loud, like every other exit from that form.
        """
        # TASK-34000.32 (L-07): no form focus target survives the Reader.
        self._media_state.form_focus_target = None
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        if self._media_state.viewer_return is None and self._selected_media_id:
            # Adaptive row activation can load the permanent reader directly,
            # without the legacy list-to-viewer opener's return receipt.
            self._media_state.viewer_return = self._capture_library_media_return(self._selected_media_id)
        self._cancel_library_media_selection_settlement()
        self._media_state.reader_session = leave_external_detail(
            self._media_state.reader_session
        )
        self._media_state.view = "list"
        # TASK-34000.18 fix round 2: the list is the stage again.
        self._media_state.highlight_held_by_reader = False
        self._media_state.editing = False
        self._media_state.edit_draft = None
        self._media_state.confirming_delete = False
        self._media_state.editing_analysis = False
        self._media_state.saving_analysis = None  # see the field (N-6)
        self._media_state.analysis_draft = None
        self._close_library_media_find()
        self._media_state.content_mode = "raw"
        self._load_library_media_list_if_needed()
        # task-21116: the exit is a canvas-child swap (viewer -> list), not
        # a whole-screen rebuild. Scheduled via ``call_next`` because this
        # seam is synchronous (Button handler + Escape action) while the
        # child replacement awaits its unmount/mount; the task-2856 AC1
        # entry-focus arm rides the same continuation so its immediate
        # attempt runs against the MOUNTED list rows.
        media_return = self._media_state.viewer_return
        self._media_state.viewer_return = None
        if media_return is not None and media_return.final_focus_policy == "row":
            # The focused Back control is about to be removed. Clear it before
            # the child swap so Textual cannot choose the replacement semantic
            # row as an implicit successor ahead of exact scroll settlement.
            self.set_focus(None)
        self.call_next(self._apply_library_media_list_return, media_return)

    def action_library_media_viewer_back(self) -> None:
        """Escape: step back ONE level in the media viewer (task-2856 AC2).

        ``check_action`` gates this to the media canvas genuinely showing
        its viewer sub-view, so it only ever fires there.

        Review round 2: Escape mirrors each sub-state's OWN Cancel
        affordance -- ``#library-media-edit-cancel`` / ``#library-media-
        delete-cancel`` / ``#library-media-analysis-cancel`` -- and lands
        back on the plain read-only viewer, never past it. Jumping straight
        to the list -- ``_exit_library_media_viewer()`` -- only happens from
        that plain viewer, with no sub-state active to discard.

        TASK-34000.22 (ADR-055 Pattern D): the two authoring forms now carry
        a draft (``edit_draft`` / ``analysis_draft``), so a form whose typed
        text differs from the saved value REFUSES this key -- the toast
        names the unsaved work and the footer chip already read "esc save
        or discard first" (``_library_media_escape_label``). Only the form's
        own "Discard changes" press (the relabelled Cancel) drops the text.
        A clean form closes in one step exactly as before -- and, like its
        Cancel, returns focus to the button that opened it (TASK-34000.32
        L-07, AC#2 as amended 2026-12-11); the delete
        confirm has nothing typed and is never vetoed -- fix round 1 (M-5):
        it is cancelled FIRST, so an armed confirm over a dirty form steps
        back to the form rather than answering with the unsaved copy.
        """
        if self._media_state.bulk_delete_in_flight:
            return
        if self._media_state.confirming_delete:
            self._media_state.confirming_delete = False
            self._sync_library_media_viewer_or_recompose()
            return
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        # TASK-34000.32 (review M3, fix round 1): with both forms open, the
        # one on the Analysis tab is the one the user can be in there, so
        # Escape closes it first; otherwise the metadata form goes first.
        analysis_first = self._media_state.editing_analysis and (
            self._media_state.reader_session.mode == "analysis"
        )
        if self._media_state.editing and not analysis_first:
            self._media_state.editing = False
            self._media_state.edit_draft = None
            self._sync_library_media_viewer_focusing(self._library_media_form_opener("edit"))
            return
        if self._media_state.editing_analysis:
            self._media_state.editing_analysis = False
            self._media_state.saving_analysis = None  # see the field (N-6)
            self._media_state.analysis_draft = None
            self._sync_library_media_viewer_focusing(self._library_media_form_opener("analysis"))
            return
        focused = self.focused
        # task-31271 seam (a): same seam as the footer's escape label, so
        # the chip and this key can never describe different outcomes.
        find_open, find_controls = self._library_media_find_state()
        if (
            find_controls is not None
            and focused is not None
            and (focused is find_controls or find_controls in focused.ancestors)
        ):
            self._close_library_media_find()
            self._after_library_media_viewer_sync("#library-media-reader-find")
            return
        if self._media_state.reader_session.more_open:
            self._media_state.reader_session = set_more_open(
                self._media_state.reader_session, False
            )
            self._after_library_media_viewer_sync("#library-media-reader-more")
            return
        # task-31272: the Items pane's own type/sort strips open over the
        # three-pane Reader too, and this action owns Escape there (the
        # list canvas's ``library_list_focus_rail`` is gated to the "list"
        # view). Close the strip first, exactly as its "esc cancel" chip
        # promises -- the same one-transient-at-a-time shape as Find/More.
        if self._close_open_library_choice_strip():
            return
        try:
            shell = self.query_one(".library-media-route", LibraryBrowseReaderShell)
        except (NoMatches, QueryError):
            self._exit_library_media_viewer()
            return
        layout = shell.effective_layout
        if focused is not None and (
            focused is shell.items or shell.items in focused.ancestors
        ):
            if layout.library_open:
                # task-31272 (critique #4, A cap 20): the ACTIVE RAIL ROW,
                # never "#library-search-input" -- landing in the rail's
                # text field made the NEXT Escape (and every letter after
                # it) typing, so leaving the Reader took three presses and
                # the middle one was invisible.
                self._focus_library_rail_action(
                    f"#library-row-{LIBRARY_ROW_BROWSE_MEDIA}"
                )
                self._register_footer_shortcuts()
            else:
                self._exit_library_media_viewer()
            return
        if focused is not None and (
            focused is shell.library or shell.library in focused.ancestors
        ):
            # task-31272: in the three-pane shell the rail row is the
            # ladder's terminus. Exiting from here used to set
            # ``_library_media_view = "list"`` while the Reader kept
            # painting the document (that layout's Items pane already shows
            # the list, so the flip changed no pixels) -- and every Reader
            # binding is gated on that flag, so Escape, ] and [ all died on
            # identical pixels (critique #4, A cap 25/31/39, and the
            # "close more" that did nothing at B cap_106).
            # ``_library_media_escape_label`` returns "" there so the
            # footer advertises no chip for a key that does nothing.
            if self._library_media_reader_exit_available(layout):
                self._exit_library_media_viewer()
            return
        # Qodo on #2367: an open Find bar is a reader substate regardless
        # of where focus sits INSIDE the reader region (F6 to the content
        # pane must not leave the bar stranded) -- Escape closes it first,
        # and _library_media_escape_label advertises exactly that. The
        # items/library-pane branches above stay untouched: their Escape
        # never consumes the reader's find state.
        if find_open:
            self._close_library_media_find()
            self._after_library_media_viewer_sync("#library-media-reader-find")
            return
        if layout.items_open:
            self._focus_library_media_items_pane()
        elif layout.library_open:
            self._focus_library_rail_action(f"#library-row-{LIBRARY_ROW_BROWSE_MEDIA}")
        else:
            self._exit_library_media_viewer()
        self._register_footer_shortcuts()

    def _library_media_find_state(self) -> tuple[bool, Widget | None]:
        """Whether the content Find bar is OPEN, plus its widget if mounted.

        task-31271 seam (a): openness is the screen's own state -- the DOM
        is one refresh behind it in both directions, so reading widget
        presence let Escape and the footer chip that describes Escape
        disagree (the chip promised "close find" over a bar the recompose
        had already removed). The state test mirrors the viewer's own
        render condition (``find_open or content_query``), so the two agree
        at rest; the widget is returned only for focus-containment tests,
        which need the real node.

        Returns:
            ``(find_open, controls)`` -- ``controls`` is ``None`` when the
            bar is closed or has not been mounted yet.
        """
        find_open = bool(self._media_state.find_open or self._media_state.content_query)
        if not find_open:
            return False, None
        try:
            return True, self.query_one("#library-media-content-search-controls")
        except (NoMatches, QueryError):
            return True, None

    def _library_media_reader_exit_available(
        self, layout: MediaReaderEffectiveLayout | None = None
    ) -> bool:
        """Whether a "back to list" exit means anything in this layout.

        task-31272: the three-pane shell shows the media list in its Items
        pane at all times, so ``_library_media_view = "list"`` changes no
        pixels there -- it only revokes every Reader binding gated on that
        flag (Escape, ] and [ died on identical pixels: critique #4, A cap
        25/31/39). Every other layout genuinely returns focus to a visible
        list, so its exit -- the "‹ Back" control, which composes exactly
        where this is True, and Escape's compact branch -- is unchanged.

        Args:
            layout: Effective shell layout to judge; read from the mounted
                shell (falling back to the screen's own copy) when omitted.

        Returns:
            True when the Reader has a real exit to offer.
        """
        if layout is None:
            try:
                layout = self.query_one(
                    ".library-media-route", LibraryBrowseReaderShell
                ).effective_layout
            except (NoMatches, QueryError):
                layout = self._media_state.reader_layout
        return not (layout.library_open and layout.items_open)

    def _library_media_escape_label(self) -> str:
        """Describe the action Escape will take from the current effective role.

        task-31272: exactly four words -- "close" (find bar, More menu, or
        an armed delete/edit cancel), "focus Items", "focus Library" and
        "back" (the compact exit) -- plus "" where Escape does nothing and
        the footer must therefore advertise nothing. Critique #4 counted
        eight distinct ``esc …`` chips live.
        """
        session = self._media_state.reader_session
        # Qodo on PR #2583 (task-32222): mirror the FIRST THREE branches of
        # ``action_library_media_viewer_back`` -- it closes the metadata-edit
        # and analysis-edit forms exactly as it closes a delete confirm, but
        # this label checked only the delete, so the footer advertised "focus
        # Items" over a form Escape would merely close. That is the same
        # chip-vs-key drift task-31272 closed at four other seams, and
        # LIBRARY_MEDIA_SUBSTATE_BACK_SHORTCUTS already promised all three
        # sub-states this one word.
        if (
            self._media_state.editing
            or self._media_state.confirming_delete
            or self._media_state.editing_analysis
        ):
            # TASK-34000.22 fix round 2 (R2-5): the key cancels an armed
            # delete confirm FIRST (``action_library_media_viewer_back``),
            # so over one the chip says that, dirty form or not.
            if self._media_state.confirming_delete:
                return "cancel"
            # TASK-34000.22: while an authoring form holds unsaved text the
            # key refuses (``action_library_media_viewer_back``), so the
            # chip names the blocker in the Prompts editor's own words
            # rather than promising a close it will not make (task-32393).
            if self._library_media_editor_dirty():
                return LIBRARY_PROMPT_DIRTY_ESCAPE_CHIP
            return "close"
        if session.more_open:
            return "close"
        # Qodo on #2386: an Items strip opened over the Reader is a
        # transient this Escape closes (see the matching branch in
        # ``action_library_media_viewer_back``), wherever focus sits.
        if self._library_open_choice_strip() is not None:
            return "close"
        focused = self.focused
        try:
            shell = self.query_one(".library-media-route", LibraryBrowseReaderShell)
        except (NoMatches, QueryError):
            return "back"
        # task-31271 seam (a): the bar's LIVE state, not its DOM presence
        # (critique #4, A cap 08/23, B cap_21) -- and the same seam Escape
        # itself reads, so the chip and the key can never disagree.
        find_open, find_controls = self._library_media_find_state()
        if (
            find_controls is not None
            and focused is not None
            and (focused is find_controls or find_controls in focused.ancestors)
        ):
            return "close"
        if focused is not None and (
            focused is shell.items or shell.items in focused.ancestors
        ):
            return "focus Library" if shell.effective_layout.library_open else "back"
        if focused is not None and (
            focused is shell.library or shell.library in focused.ancestors
        ):
            # task-31272: no chip where Escape is inert (see the matching
            # branch in ``action_library_media_viewer_back``).
            return (
                "back"
                if self._library_media_reader_exit_available(shell.effective_layout)
                else ""
            )
        # Qodo on #2367: with the Find bar open, a reader-region Escape
        # closes it first (see action_library_media_viewer_back) -- the
        # label says so even when focus has left the bar (F6 to content).
        if find_open:
            return "close"
        if shell.effective_layout.items_open:
            return "focus Items"
        if shell.effective_layout.library_open:
            return "focus Library"
        return "back"

    def _reset_library_media_search_on_mode_change(self, new_mode: str) -> None:
        """Drop the in-item search when the Reader actually changes tab.

        task-28026: each Reader tab searches its own corpus (the analysis
        text vs the transcript), so a real mode transition clears the active
        query, its match index, and the one-slot match memo rather than
        carrying one tab's highlights -- and a possibly out-of-range match
        index -- onto the other tab's text. A no-op re-press of the current
        mode leaves the search intact.

        Args:
            new_mode: The Reader mode being switched to.
        """
        if new_mode != self._media_state.reader_session.mode:
            self._close_library_media_find()
            self._media_state.content_match_memo = None

    def _close_library_media_find(self) -> None:
        """Reset the content Find bar: collapsed, no query, first match.

        task-31237: one seam for every reset path (item open, viewer exit,
        rail switch, delete, mode change, Escape) so a stale ``find_open``
        can never hold the bar open across a context the query reset
        already abandoned.
        """
        self._media_state.find_open = False
        self._media_state.content_query = ""
        self._media_state.content_match_index = 0

    def _library_media_find_unavailable_reason(self) -> str:
        """Why Find cannot open on the current Reader tab, or "" (Qodo on #2378)."""
        detail = self._media_state.detail
        analysis = detail_analysis_text(detail) if isinstance(detail, Mapping) else ""
        return analysis_find_unavailable_reason(
            mode=self._media_state.reader_session.mode,
            analysis=analysis,
            generating=self._media_state.generating_analysis,
            editing=self._media_state.editing_analysis,
            external=self._media_state.reader_session.external_detail,
        )

    @on(Button.Pressed, "#library-media-reader-find")
    def handle_library_media_reader_find(self, event: Button.Pressed) -> None:
        """Open (or close) the Find bar for the tab being read.

        Args:
            event: The Find button press.
        """
        event.stop()
        self._toggle_library_media_find()

    def action_library_media_reader_find(self) -> None:
        """Open (or close) the Reader's Find bar from the keyboard (task-32348).

        The same gesture the Find button performs -- one implementation, so
        the key can never diverge from the control (the ``check_action``
        gate is the same reason string the button's own disabled state
        reads). On Conversations the same key toggles that reader's Find
        bar (PR #4026, LIB-08).
        """
        if self._library_selected_row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS:
            from .library_keyboard_focus import toggle_conversation_find

            toggle_conversation_find(self)
            return
        self._toggle_library_media_find()

    def _toggle_library_media_find(self) -> None:
        """Open the Find bar for the tab being read, or close an open one."""
        if self._media_state.find_open:
            # task-31269 AC4: Find is a toggle -- a second press closes the
            # bar (live: it did nothing while the bar was open).
            self._close_library_media_find()
            self._sync_library_media_viewer_or_recompose()
            return
        reason = self._library_media_find_unavailable_reason()
        if reason:
            # Qodo on #2378: nothing to mount on this tab -- never arm
            # find_open silently (the button is already disabled with the
            # same reason; this guards the action path).
            self.notify(reason, severity="warning")
            return
        # task-31269: Find searches the tab you are reading. The Analysis
        # tab's bar is gated exactly like Read's now, so Find no longer
        # jumps Analysis -> Read (task-28026's transition predates the
        # collapsed bar). A same-mode reset is a no-op by design.
        self._reset_library_media_search_on_mode_change(
            self._media_state.reader_session.mode
        )
        # task-31237: the bar is collapsed until this gesture opens it; the
        # token below is what lets its mount take focus -- once.
        self._media_state.find_open = True
        self._media_state.find_focus_pending = True
        self._after_library_media_viewer_sync(
            self._focus_library_media_content_search_input
        )

    def _after_library_media_viewer_sync(
        self, follow_up: str | Callable[[], object]
    ) -> None:
        """Sync the media viewer, then run ``follow_up`` against its NEW children.

        task-31633 / Qodo High on #2470 ("Readers lose keys after escape").
        A viewer-scoped sync rebuilds the Reader on the VIEWER's message pump,
        and ``screen.call_after_refresh`` queues onto the SCREEN's -- two
        pumps with no ordering. Measured on 43b0a7440 with the screen seam:
        Escape from inside the More disclosure focused the control the
        recompose was about to detach, Textual re-picked focus for the pruned
        widget, and task-31567's restore (its captured identity gone with the
        rest of the children) fell back to the media list row -- focus out of
        the Reader entirely, so the next Escape acted on the list.

        So the follow-up rides the viewer's own post-recompose hook, and is
        CHAINED behind whatever is already queued there rather than replacing
        it: ``queue_after_recompose`` replaces, and the sync above just
        queued task-31567's restore on that same one slot (that is how
        task-31567 lost a receipt's "land on Undo"). Order inside the chain:
        our ``_focus_library_control`` DEFERS (``Widget.focus`` goes through
        ``app.call_later``), so when the chained restore runs, focus is still
        wherever the recompose left it and the restore does its own landing
        (the captured identity, else the list entry); the deferred focus then
        lands on the target and wins. The transient is benign -- the list
        entry is focused with ``scroll_visible=False`` and the programmatic
        marker armed -- and when the target is not composed at all the focus
        call no-ops and the restore's landing stands.

        Args:
            follow_up: A Library control selector to focus once the sync has
                landed (``"#library-media-reader-more"``), or a zero-argument
                callable to run there instead.

        Returns:
            None.
        """
        self._sync_library_media_viewer_or_recompose()
        self._queue_after_library_media_viewer_recompose(
            partial(self._focus_library_control, follow_up)
            if isinstance(follow_up, str)
            else follow_up
        )

    def _queue_after_library_media_viewer_recompose(
        self,
        callback: Callable[[], object],
        viewer: LibraryMediaViewer | None = None,
    ) -> None:
        """Run ``callback`` against the viewer's NEW children.

        Split out of ``_after_library_media_viewer_sync`` for task-31950:
        ``_sync_library_media_viewer_state``'s own tail queues follow-ups
        too -- the edit-Save mutation gate and the load path's progress
        restore -- and both read children the rebuild it just asked for is
        about to replace. On the screen's pump they took the same race,
        only quieter: measured, the gate flushed before the recomposed Save
        mounted, returned on ``NoMatches``, and the edit form came up with
        a live Save on top of an unsettled write.

        Args:
            callback: Zero-argument follow-up to run once the rebuild lands.
            viewer: The viewer being synced, when the caller already holds
                it (the sync's tail does); looked up otherwise.

        Returns:
            None.
        """
        if viewer is None:
            viewer = self._mounted_library_media_viewer()
        # ``refresh(recompose=True)`` arms this flag synchronously and only
        # ``_check_recompose`` (on the viewer's pump) clears it, before
        # awaiting ``recompose()``; read here with no await in between it is
        # the honest
        # answer to "did THIS sync hand the rebuild to the viewer's pump?".
        # False covers both cases where the hook would swallow the follow-up
        # instead of ordering it: the no-change short-circuit (nothing is
        # rebuilt, so nothing ever fires the hook and the target is still
        # mounted anyway) and the whole-screen fallback (the screen's pump
        # owns the ordering, and this viewer is the one being torn down).
        if viewer is None or not getattr(viewer, "_recompose_required", False):
            self.call_after_refresh(callback)
            return
        pending = viewer._post_recompose_callback

        def callback_then_pending() -> None:
            # Qodo on #2473: ``finally``, not a bare sequence. A raising
            # follow-up (the scroll-progress restore is one) used to take
            # task-31567's focus restore down with it and strand focus on a
            # pane grip -- the exact defect that restore exists to prevent.
            # The exception still propagates; only the ordering guarantee
            # changes. (If ``pending()`` itself raises inside the ``finally``,
            # its exception replaces the follow-up's -- accepted: the restore
            # is the invariant, and both surface in the log either way.)
            try:
                callback()
            finally:
                if pending is not None:
                    pending()

        viewer.queue_after_recompose(callback_then_pending)

    def action_library_media_read_later(self) -> None:
        """Keyboard 'l': toggle read-it-later for the open item (task-28027)."""
        self._start_library_media_read_later_toggle()

    def action_library_media_use_in_console(self) -> None:
        """Keyboard 'c': hand the open item to Console (task-28027)."""
        self._open_selected_media_handoff()

    def action_library_media_move_to_trash(self) -> None:
        """Keyboard 't': arm the inline delete confirmation (task-28027).

        Mirrors ``handle_library_media_delete`` -- arming only; the actual
        trash write still needs the confirm affordance.
        """
        # TASK-34000.22 fix round 2 (R2-5): same refusal as the button.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        self._media_state.confirming_delete = True
        self._media_state.delete_receipt_ids = ()
        self._sync_library_media_viewer_or_recompose()

    def _open_selected_media_handoff(self) -> None:
        """Stage the media item open in the viewer into Console, linking it on use.

        TASK-34000.24: the per-item workspace gate used to refuse every
        media item on a fresh profile with a sentence naming an action that
        does not exist for media ("Copy or link this media into workspace
        workspace-default …"). Notes (task-32536) and conversations
        (task-32107) already link on use; media now takes the same path
        through the shared seam's ONE decision (``decide_link_on_use``,
        fix round 1 I-2): a block a LINK can resolve -- or an item the
        depth state never sampled (I-1: the sample holds the first 50 local
        media) -- is resolved by linking the item into the active workspace,
        then staging, with a receipt ("Linked to Local Default · staged in
        Console") and an Undo in the Reader; only a sampled row whose block a
        link cannot resolve refuses, with its own sentence; no active
        workspace is the global scope (task-15120) and stages as-is; a server
        detail stages as-is. An item already in the workspace stages with the
        "Already linked" receipt. The notes rule holds: Console's availability
        is read BEFORE the write, and a membership this press added is
        unlinked again if Console refuses the hand-off -- which
        ``open_chat_with_handoff`` now reports (fix round 1, M-1), so the
        receipt never claims "staged" for a refused stage.
        """
        # TASK-34000.22 fix round 2 (R2-3): refused BEFORE any link or
        # stage -- the navigation veto alone came after the membership row
        # and the "staged in Console" receipt had been written, and the
        # stale hand-off then applied on the next Console visit.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        workspace_state = self._library_workspace_depth_state()
        payload = self._selected_media_handoff_payload()
        notify = getattr(self.app_instance, "notify", None)

        def say(message: str, severity: str = "warning") -> None:
            if callable(notify):
                notify(message, severity=severity, markup=False)

        if payload is None:
            say("Open a media item before using it in Console.")
            return
        open_chat_with_handoff = getattr(
            self.app_instance, "open_chat_with_handoff", None
        )
        # Read BEFORE the link below: a hand-off that cannot succeed must
        # not write a membership (the notes hand-off's rule).
        if not callable(open_chat_with_handoff):
            say("Console handoff is unavailable for Library Media.")
            return
        item_id = str(payload.source_id or "")
        registry = getattr(self.app_instance, "workspace_registry_service", None)
        decision = decide_link_on_use(
            workspace_state.source_rows,
            registry,
            item_type=payload.item_type,
            item_id=item_id,
            title=payload.title,
            local=not self._media_state.reader_session.external_detail,
        )
        if decision.kind == "refuse":
            say(decision.copy)
            return
        link = decision.result
        if link is not None and link.written:
            # The cached eligibility that sent us here is stale now; without
            # this the rail and the next press would still call the item
            # blocked.
            self._invalidate_library_workspace_depth_state()
        try:
            staged = open_chat_with_handoff(payload, action_label="Use in Console")
        except Exception:
            logger.opt(exception=True).warning("Library media Console handoff failed.")
            staged = False
            failure = (
                "Can't use this media in Console — Console could not take it. "
                "Next: try again."
            )
        else:
            # ``None`` is a caller that does not report (a test double, an
            # older seam): treat it as staged, as before; only an explicit
            # ``False`` is a refusal -- and that one has already notified.
            failure = ""
        if staged is False:
            if link is not None and link.written:
                outcome = unlink_item_from_workspace(
                    registry,
                    link.workspace_id,
                    item_type=payload.item_type,
                    item_id=item_id,
                )
                self._invalidate_library_workspace_depth_state()
                if outcome is UnlinkOutcome.FAILED:
                    say(
                        "Can't use this media in Console — Console could not take "
                        f"it, and the media stayed linked to {link.workspace_name}. "
                        "Next: try again."
                    )
                    return
            if failure:
                say(failure)
            return
        if link is not None:
            self._set_library_media_link_receipt(
                workspace_id=link.workspace_id,
                workspace_name=link.workspace_name,
                item_id=item_id,
                written=link.written,
            )

    def _set_library_media_link_receipt(
        self,
        *,
        workspace_id: str,
        workspace_name: str,
        item_id: str,
        written: bool,
    ) -> None:
        """Record the workspace the last "Use in Console" press linked into.

        The id is stored beside the NAME because Undo has to remove the
        membership a press here added, not whatever is active by the time
        it is pressed (the conversation reader's review fix round 1). An
        "Already linked" press keeps the Undo of an earlier press on the
        same item and workspace: the membership is still the one this
        session wrote.

        Args:
            workspace_id: The linked workspace's id.
            workspace_name: Its display name, for the receipt line.
            item_id: The media membership id the receipt names.
            written: Whether THIS press inserted the membership.
        """
        prior = self._media_state.link_receipt
        undo_offered = written or (
            prior is not None
            and prior.undo_offered
            and prior.item_id == item_id
            and prior.workspace_id == workspace_id
        )
        self._media_state.link_receipt = LibraryMediaLinkReceipt(
            workspace_id=workspace_id,
            workspace_name=workspace_name,
            item_id=item_id,
            written=written,
            undo_offered=undo_offered,
        )
        self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, "#library-media-link-undo")
    def handle_library_media_link_undo(self, event: Button.Pressed) -> None:
        """Remove the membership the last "Use in Console" press added.

        The exact inverse of the link in ``_open_selected_media_handoff``:
        the RECEIPT's workspace by id (never the active one), the receipt
        cleared, the cached eligibility invalidated, the Reader re-synced.

        Fix round 1: a press that lands after the workspace moved elsewhere
        (switched from Console, say) must not remove a membership of a
        workspace that is no longer active -- it says so once and re-syncs
        the Reader so the dead control disappears (M-3); and a membership
        that is already gone is the outcome the user wanted, so the receipt
        clears instead of looping on "could not be undone" (M-4).

        Args:
            event: The Undo button press.
        """
        event.stop()
        receipt = self._media_state.link_receipt
        payload = self._selected_media_handoff_payload()
        open_item_id = str(payload.source_id or "") if payload is not None else ""
        notify = getattr(self.app_instance, "notify", None)

        def say(message: str) -> None:
            if callable(notify):
                notify(message, severity="warning", markup=False)

        block = self.library_media_link_receipt_block(open_item_id)
        if receipt is None or not open_item_id or block in ("no_receipt", "other_item"):
            self._sync_library_media_viewer_or_recompose()
            return
        if block == "registry_unavailable":
            # Fix round 2 (item 4): a registry that is missing or cannot be
            # read is not a workspace that moved -- say which (the M-6
            # sentence) and withhold the control.
            say(registry_unavailable_copy("media"))
            self._sync_library_media_viewer_or_recompose()
            return
        if block == "workspace_inactive" or not receipt.undo_offered:
            say(
                "This link was made in a workspace that is no longer active, "
                "so it can't be undone from here."
            )
            self._sync_library_media_viewer_or_recompose()
            return
        registry = getattr(self.app_instance, "workspace_registry_service", None)
        outcome = unlink_item_from_workspace(
            registry,
            receipt.workspace_id,
            item_type="media",
            item_id=receipt.item_id,
        )
        if outcome is UnlinkOutcome.FAILED:
            say("This link could not be undone. Try again.")
            return
        self._media_state.link_receipt = None
        self._invalidate_library_workspace_depth_state()
        self._sync_library_media_viewer_or_recompose()

    # -- TASK-36952.3.2 movers (24), byte-for-byte, original file order --
    def _claim_library_media_mutation(
        self,
        work: Coroutine[Any, Any, None],
        *,
        on_failure: Callable[[], object] | None = None,
    ) -> None:
        """Claim the shared write interlock, fence reads, and schedule ``work``.

        task-31220: the ONE place ``_library_media_bulk_delete_in_flight``
        is taken (ADR-055's one-flag, one-group rule made structural). Every
        worker body releases it in a ``finally``, so the only unrecoverable
        window was a claim that never reached a worker at all -- if fencing
        or ``run_worker`` raised, the coroutine was never awaited, no
        ``finally`` ran, and Media stayed wedged behind ``Media change in
        progress.`` until the app restarted (critique #5). Releasing here
        makes "the interlock is released on every path" true by
        construction rather than by auditing six hand-written call sites.

        Args:
            work: The mutation coroutine to run under the interlock.
            on_failure: Roll back a SURFACE-level claim the caller took
                before this seam (Qodo on #2412: both Trash handlers claim
                their controller -- generation advanced,
                ``mutation_pending=True`` published -- before calling here,
                and releasing only the shared flag left Trash's own
                controls disabled and its refreshes dropped for the rest of
                the session). Runs after the shared release, mirroring the
                worker bodies' own ``finally`` order, and can never replace
                the fence/scheduling error the caller needs.

        Returns:
            None.
        """
        self._media_state.bulk_delete_in_flight = True
        try:
            self._begin_library_media_mutation()
            self.run_worker(work, exclusive=True, group="library_media_bulk_delete")
        except BaseException:
            # Review M-3: a worker cancelled BEFORE its first step runs no
            # ``finally``, so the flag would survive -- but nothing cancels
            # this group (only node removal / app teardown does), and the
            # flag dies with the screen. Do NOT "fix" that with a second
            # flag; ADR-055's one-flag rule is what this seam exists for.
            work.close()
            # Review M-1: the release already happened (the flag is cleared
            # before any DOM work), so a failure repainting the canvas must
            # not replace the fence/scheduling error the caller needs.
            with suppress(Exception):
                self._complete_library_media_mutation()
            if on_failure is not None:
                with suppress(Exception):
                    on_failure()
            raise

    def _begin_library_media_mutation(self) -> MediaBrowseScope:
        """Fence page/facet reads before the shared durable Media write."""
        if self._media_state.mutation_scope is None:
            self._media_state.mutation_scope = (
                self._library_media_browse_controller.begin_mutation()
            )
            self._media_state.mutation_authority = (
                self._media_state.lifecycle_generation
            )
            self._media_state.type_choices_visible = False
            self._media_state.sort_choices_visible = False
            # TASK-34000.32 (L-19): the Keywords… chooser does not outlive
            # select mode or a Media write.
            self._media_state.keyword_choices_visible = False
            self._sync_library_media_browse_state(None)
            self._sync_library_media_viewer_mutation_gate()
        return self._media_state.mutation_scope

    def _complete_library_media_mutation(
        self,
        *,
        committed: bool = False,
        remove_ids: tuple[str, ...] = (),
        upsert_items: tuple[Mapping[str, Any], ...] = (),
        focus_identity: str = "",
    ) -> None:
        """Release the write interlock and refresh its full applied scope.

        Args:
            focus_identity: Control the completion refresh should land focus
                on. That refresh recomposes the canvas and destroys whatever
                the mutation's own tail focused (task-31220: live at 100x30
                it ate the bulk-delete receipt's just-focused Undo), so a
                mutation that owns a post-refresh focus target must send it
                through here.

        task-31275: every committed Media write completes the SAME way,
        Trash-surface Restore and permanent delete included. The
        honest-stale gate (``Media changed; retry to load a current
        page.``) exists for changes the app did NOT make; leaving a
        mutation the app performed itself fenced-and-stale demanded a
        manual Retry for a change the screen already knew about.
        """
        scope = self._media_state.mutation_scope
        has_authority = (
            self._media_state.mutation_authority
            == self._media_state.lifecycle_generation
        )
        self._media_state.mutation_scope = None
        self._media_state.mutation_authority = None
        self._media_state.bulk_delete_in_flight = False
        # TASK-34000.40 review R1 N-2: the metadata form's "Media change in
        # progress." refusal ends with the interlock it named.
        viewer = self._mounted_library_media_viewer()
        if viewer is not None:
            viewer.show_form_status("edit", "")
        if not committed and not remove_ids and not upsert_items:
            if has_authority:
                # TASK-34000.32 (L-19): a write that changed nothing still
                # lands its caller's focus target (only Keywords… passes one
                # without committing).
                self._sync_library_media_browse_state(focus_identity or None)
            return
        controller = self._library_media_browse_controller
        controller.reconcile_committed_mutation(
            remove_ids=remove_ids,
            upsert_items=upsert_items,
        )
        refresh_scope = scope or controller.mutation_refresh_scope
        if (
            not has_authority
            or self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
        ):
            return
        controller.request(refresh_scope, focus_identity=focus_identity or None)
        controller.request_facets(fingerprint=refresh_scope.fingerprint)

    def _library_media_mutation_summary(
        self,
        media_id: str,
        record: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Normalize one known restored row for stale retained display.

        The restore seam does not project ``has_analysis``, so the marker
        reads as absent until the next page fetch replaces this placeholder
        -- understating rather than inventing an analysis. ``reviewed`` is
        decorated from the active review set, never carried here.
        """
        backing_id = self._required_library_media_backing_id(media_id)
        return {
            "id": f"local:media:{backing_id}",
            "backing_media_id": backing_id,
            "title": record.get("title"),
            "media_type": record.get("media_type", record.get("type")),
            "updated_at": record.get("updated_at", record.get("last_modified")),
            "has_analysis": bool(record.get("has_analysis")),
            "reviewed": None,
        }

    def _reset_library_media_reader_to_no_selection(self) -> None:
        """Clear the Reader to its no-selection placeholder (task-32043).

        Called when the item the Reader is painting leaves the visible set --
        a 0-result filter, or the loaded item deleted -- so the Reader stops
        showing an item the Items list beside it no longer holds. Mirrors the
        single-item viewer delete's own "no surviving neighbour" reset
        (``_delete_library_media_item``): the session is rebuilt empty (its
        request generation bumped so any in-flight detail settle is rejected,
        the Reader mode preserved) and the selection anchor plus cached detail
        are dropped, so the viewer repaints ``READER_EMPTY_COPY`` and the
        canvas returns to its list view.
        """
        # TASK-34000.32 (L-07): no form focus target survives the Reader.
        self._media_state.form_focus_target = None
        session = self._media_state.reader_session
        self._media_state.reader_session = LibraryMediaReaderSessionState(
            request_generation=session.request_generation + 1,
            mode=session.mode,
        )
        # TASK-34000.18 fix round 2: nothing held, nothing to hold for.
        self._media_state.highlight_held_by_reader = False
        self._media_state.selected_media_id = ""
        self._media_state.view = "list"
        self._media_state.detail = None
        self._media_state.composed_detail = None
        self._media_state.highlights = []
        self._media_state.editing = False
        self._media_state.editing_analysis = False
        self._media_state.saving_analysis = None  # see the field (N-6)
        # TASK-34000.22 fix round 1 (I-2): the forms go with the item they
        # were typed for -- a reset that cleared the flags but left the
        # drafts kept the dirty predicate true for a form nobody could see.
        self._media_state.edit_draft = None
        self._media_state.analysis_draft = None
        self._media_state.confirming_delete = False
        self._close_library_media_find()
        self._media_state.content_mode = "raw"

    @on(Button.Pressed, "#library-media-export-selected")
    async def handle_library_media_export_selected(self, event: Button.Pressed) -> None:
        """Open the export canvas scoped to the currently selected media ids."""
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        # Defensive: an empty selection would resolve to a whole-source export
        # (empty ids == whole source); the button is disabled at 0 selected.
        if not self._media_state.row_selection.count:
            return
        # TASK-34000.32 (amendment point 4): Export resolves ids without a
        # read, so the basket is checked here; what is gone is named,
        # dropped, and not exported. The rest export in selection order.
        try:
            resolved, unresolved = await self._resolve_library_media_basket(
                self._media_state.row_selection.ordered_ids
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Resolving the Media selection for Export failed."
            )
            if (notify := _media_app_notify_fn(self)) is not None:
                notify(
                    "Couldn't check the selected items; nothing was exported.",
                    severity="warning",
                )
            return
        await self._drop_unresolved_library_media_selection(unresolved, action="Export")
        if not resolved:
            return
        await self._open_library_export_canvas(ExportScope(kind="media", ids=resolved))

    async def _resolve_library_media_basket(
        self, canonical_ids: Sequence[str]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Split basket ids into those the Library still has and those it lost.

        TASK-34000.32 (ADR-067 amendment point 4). One allowlist read per 200
        ids (``search_media(id_allowlist=…)``, trash excluded), off the event
        loop. An id with no backing id, or one the read does not return, is
        unresolved. Every bulk action that acts on the basket asks this
        first (Review, Export, Analyze's run, Delete's arm and its confirm).

        Args:
            canonical_ids: The basket, in selection order.

        Returns:
            ``(resolved, unresolved)``, each in selection order.

        Raises:
            RuntimeError: The scope service has no ``search_media``, or a
                read returned no item list.
            Exception: Whatever the read raised. The caller reports it and
                drops nothing: an unreadable Library is not a refusal.
        """
        service = _media_reading_scope_service(self)
        search = getattr(service, "search_media", None)
        if not callable(search):
            raise RuntimeError("Media search is unavailable.")
        backing = {
            canonical: library_media_int_backing_id(canonical)
            for canonical in canonical_ids
        }
        wanted = [b for b in dict.fromkeys(backing.values()) if b is not None]
        found: set[int] = set()
        for start in range(0, len(wanted), 200):
            chunk = wanted[start : start + 200]
            payload = await self._run_library_service_call(
                search,
                mode="local",
                query="",
                library_summary=True,
                isolate_in_worker=True,
                id_allowlist=chunk,
                limit=len(chunk),
                offset=0,
            )
            items = payload.get("items") if isinstance(payload, Mapping) else None
            # Fix round 1 (review minor 3): a payload that is not an item list
            # is a failed read, never "every selected item is gone".
            if not isinstance(items, (list, tuple)):
                raise RuntimeError("Media search returned no item list.")
            found.update(int(item["backing_media_id"]) for item in items)
        resolved = tuple(c for c in canonical_ids if backing[c] in found)
        unresolved = tuple(c for c in canonical_ids if backing[c] not in found)
        return resolved, unresolved

    async def _drop_unresolved_library_media_selection(
        self, canonical_ids: Sequence[str], *, action: str
    ) -> None:
        """Report ``canonical_ids`` by name and drop them from the basket.

        ADR-067 amendment point 4: "reported per item" (fix round 2). The
        toast is literal (``markup=False``): it carries stored titles.
        """
        if not canonical_ids:
            return
        titles = await self._library_media_item_titles(canonical_ids)
        self._media_state.row_selection.discard_all(canonical_ids)
        if (notify := _media_app_notify_fn(self)) is not None:
            notify(
                library_media_unresolved_notice(action, len(canonical_ids), titles),
                severity="warning",
                markup=False,
            )
        _sync_library_canvas(self, "media")

    async def _library_media_item_titles(
        self, canonical_ids: Sequence[str]
    ) -> tuple[str, ...]:
        """Titles for the first items a per-item report names, in order.

        TASK-34000.32 fix round 2. The page's rows answer first; the rest
        come from one allowlist read that also sees Trash and soft-deleted
        rows, where a dropped item usually is. An item no read returns reads
        "Media item N", and a read that fails costs only the names: a name
        never withholds the report.

        Args:
            canonical_ids: The reported ids, in selection order.

        Returns:
            One title per id, for at most ``LIBRARY_MEDIA_REPORT_NAMES`` ids.
        """
        ids = tuple(canonical_ids[:LIBRARY_MEDIA_REPORT_NAMES])
        titles: dict[str, str] = {}
        controller = getattr(self, "_library_media_browse_controller", None)
        for item in getattr(controller, "retained_items", ()) or ():
            if str(item.get("id")) in ids:
                titles[str(item.get("id"))] = str(item.get("title") or "")
        backing = {c: library_media_int_backing_id(c) for c in ids if c not in titles}
        wanted = [b for b in dict.fromkeys(backing.values()) if b is not None]
        search = getattr(
            _media_reading_scope_service(self),
            "search_media",
            None,
        )
        read: dict[int, str] = {}
        if wanted and callable(search):
            with suppress(Exception):
                payload = await self._run_library_service_call(
                    search,
                    mode="local",
                    query="",
                    library_summary=True,
                    isolate_in_worker=True,
                    id_allowlist=wanted,
                    include_trash=True,
                    include_deleted=True,
                    limit=len(wanted),
                    offset=0,
                )
                for item in payload.get("items") or ():
                    read[int(item["backing_media_id"])] = str(item.get("title") or "")
        return tuple(
            titles[c] if c in titles else read.get(backing[c], f"Media item {backing[c] or c}")
            for c in ids
        )

    async def _review_library_media_basket(self, canonical_ids: tuple[str, ...]) -> None:
        """Worker: resolve the basket, report and drop what is gone, review the rest.

        The screen's ``_review_selected_worker`` keeps building the set (its
        own allowlist read orders it in selection order, Task 6). A failed
        resolve reports and drops nothing.
        """
        try:
            resolved, unresolved = await self._resolve_library_media_basket(
                canonical_ids
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Resolving the Media selection for Review failed."
            )
            if (notify := _media_app_notify_fn(self)) is not None:
                notify(
                    "Couldn't check the selected items; no review set was built.",
                    severity="warning",
                )
            return
        await self._drop_unresolved_library_media_selection(unresolved, action="Review")
        backing_ids = tuple(
            backing_id
            for backing_id in (library_media_int_backing_id(c) for c in resolved)
            if backing_id is not None
        )
        if backing_ids:
            await self._review_selected_worker(backing_ids)

    @on(Button.Pressed, "#library-media-delete-selected")
    def handle_library_media_delete_selected(self, event: Button.Pressed) -> None:
        """Arm the bulk-delete confirmation for the current media selection (task-2853 AC3).

        Mirrors the single-item viewer delete's own two-step armed-button
        pattern (``handle_library_media_delete``): the first press never
        deletes, it only swaps the normal select-mode toolbar for the
        confirm copy + Delete/Cancel row. TASK-34000.32 (ADR-067 amendment
        point 4): the basket is resolved first, off the event loop
        (``_arm_library_media_bulk_delete``), so the question counts only
        items the Library still has.

        Args:
            event: Button press event emitted by "Delete selected".
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        # Defensive: the button is disabled at 0 selected (mirrors "Export
        # selected"'s own guard).
        if not self._media_state.row_selection.count:
            return
        self.run_worker(
            self._arm_library_media_bulk_delete(
                self._media_state.row_selection.ordered_ids
            ),
            group="library_media_bulk_delete_arm",
            exclusive=True,
            exit_on_error=False,
        )

    async def _arm_library_media_bulk_delete(self, canonical_ids: tuple[str, ...]) -> None:
        """Worker: resolve the basket, report and drop what is gone, then arm.

        TASK-34000.32 (ADR-067 amendment point 4; Task 6 review I-1):
        ``delete_media_item`` answers ``ok`` for an id already in Trash, so
        an item trashed elsewhere was counted in the question, on the
        receipt and off the rail, and came back on Undo. A failed read
        drops nothing and arms nothing.

        Args:
            canonical_ids: The basket at the press, in selection order.
        """
        try:
            resolved, unresolved = await self._resolve_library_media_basket(
                canonical_ids
            )
        except Exception:
            logger.opt(exception=True).warning(
                "Resolving the Media selection for Delete failed."
            )
            self._notify_library_media_delete_warning(_BASKET_UNREADABLE_DELETE)
            return
        # The read took a moment: a Done, or a write that claimed the
        # interlock meanwhile, retires this press as the guards above would.
        if not self._media_state.select_mode or self._media_state.bulk_delete_in_flight:
            return
        await self._drop_unresolved_library_media_selection(unresolved, action="Delete")
        # Re-review N-2: the drop's title read is one more moment for either.
        if (
            not resolved
            or not self._media_state.select_mode
            or self._media_state.bulk_delete_in_flight
            or not self._media_state.row_selection.count
        ):
            return
        self._media_state.confirming_bulk_delete = True
        # TASK-34000.32 (L-19, review minor 7): the question replaces the
        # select toolbar, and the Keywords… chooser with it; Cancel must not
        # bring the chooser back.
        self._media_state.keyword_choices_visible = False
        # task-4022: a new confirmation supersedes any receipt still
        # showing from a previous bulk delete -- this action's own
        # completion will set a fresh one.
        self._media_state.delete_receipt_ids = ()
        _sync_library_canvas(self, "media")
        # task-3020 AC2: arming/cancelling the confirmation flips which
        # footer set ``_library_footer_shortcuts_for_current_state``
        # selects, but ``_sync_library_canvas`` is a CANVAS-scoped update
        # that deliberately skips the footer widget (see its own
        # docstring) -- unlike the single-item viewer's own confirm
        # (``handle_library_media_delete``), which always does a full
        # ``self.refresh(recompose=True)`` and gets this for free via
        # ``compose_content``. Without this explicit call the footer would
        # keep showing the plain list's stale "esc focus rail" hint while
        # the confirmation is armed (live-verified before this line was
        # added).
        self._register_footer_shortcuts()

    def _cancel_library_media_bulk_delete(self) -> None:
        """Dismiss the pending bulk-delete confirmation without deleting anything.

        Shared by the confirm row's own "Cancel" button
        (``handle_library_media_bulk_delete_cancel``) and Escape
        (``action_library_media_bulk_delete_cancel``, task-3020 AC2) --
        one seam, not two paths that could drift.
        """
        self._media_state.confirming_bulk_delete = False
        _sync_library_canvas(self, "media")
        # See the matching comment in ``_arm_library_media_bulk_delete``
        # -- the footer must be explicitly refreshed here too.
        self._register_footer_shortcuts()

    @on(Button.Pressed, "#library-media-bulk-delete-cancel")
    def handle_library_media_bulk_delete_cancel(self, event: Button.Pressed) -> None:
        """Dismiss the pending bulk-delete confirmation without deleting anything.

        Args:
            event: Button press event emitted by the confirm row's "Cancel".
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        self._cancel_library_media_bulk_delete()

    @on(Button.Pressed, "#library-media-bulk-delete-confirm")
    def handle_library_media_bulk_delete_confirm(self, event: Button.Pressed) -> None:
        """Hand the confirmed bulk delete off to a worker (task-2853 AC3).

        Reads the selection synchronously (before any recompose could
        change it) and hands the frozen id tuple to
        ``_delete_library_media_basket`` (it resolves the tuple, then
        deletes through ``_delete_library_media_selection``) -- mirroring how
        ``handle_library_media_delete_confirm`` reads ``_selected_media_id``
        synchronously for the single-item case.

        task-3020 AC1: guarded by ``_library_media_bulk_delete_in_flight``,
        checked and set BEFORE the worker is scheduled -- the confirm
        button stays visible and enabled until the worker's own
        completion recompose swaps it away, so a fast double-press would
        otherwise read the same frozen selection twice and hand off two
        workers over the same ids (harmless for ``mark_as_trash``, which
        is idempotent, but the second worker's own rail-count decrement
        would double-count). ``exclusive=True``/``group=`` is added too as
        a second line of defense, matching this screen's other single-
        flight workers (e.g. ``library_note_save``).

        P1 re-critique finding 3: the same flag and the same worker
        ``group`` are now shared with ``handle_library_media_bulk_delete_
        undo`` -- see the flag's own declaration for why. A press here
        while an Undo is still running is refused exactly like a double-
        press on this same button always was.

        Args:
            event: Button press event emitted by the confirm row's "Delete".
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        media_ids = self._media_state.row_selection.ordered_ids
        if not media_ids:
            self._media_state.confirming_bulk_delete = False
            _sync_library_canvas(self, "media")
            return
        self._claim_library_media_mutation(self._delete_library_media_basket(media_ids))

    async def _delete_library_media_basket(self, media_ids: tuple[str, ...]) -> None:
        """Mutation worker: resolve the confirmed basket again, then delete it.

        TASK-34000.32 (ADR-067 amendment point 4; Task 6 review I-1). The
        arm counted the basket, but an item may have been trashed elsewhere
        while the question stood. So the basket is resolved right before the
        calls: what is gone is named and dropped, and only the rest reach
        ``_delete_library_media_selection``. An item trashed after this read
        answers ``already_trashed``, and that loop drops it the same way, so
        its receipt, rail count and Undo cover only what it trashed. A
        failed read deletes nothing and drops nothing. Every path that does
        not hand off releases the interlock the confirm claimed.

        Args:
            media_ids: The confirmed basket, in selection order.
        """
        handed_off = False
        try:
            try:
                resolved, unresolved = await self._resolve_library_media_basket(
                    media_ids
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Resolving the Media selection for Delete failed."
                )
                self._notify_library_media_delete_warning(_BASKET_UNREADABLE_DELETE)
                resolved = ()
            else:
                await self._drop_unresolved_library_media_selection(unresolved, action="Delete")
            if resolved:
                handed_off = True
                await self._delete_library_media_selection(resolved)
                return
            # Nothing to delete: withdraw the question; select mode stays.
            self._media_state.confirming_bulk_delete = False
            _sync_library_canvas(self, "media")
            self._register_footer_shortcuts()
        finally:
            if not handed_off:
                self._complete_library_media_mutation()

    async def _delete_library_media_selection(self, media_ids: tuple[str, ...]) -> None:
        """Soft-delete every selected Library media item (task-2853 AC3).

        Reuses the exact seam ``_delete_library_media_item`` uses for the
        single-item viewer delete --
        ``media_reading_scope_service.delete_media_item(mode="local",
        media_id=...)``, which for the local backend moves the item to
        trash via ``MediaDatabase.mark_as_trash`` (the app's existing
        soft-deletion pattern -- never raw SQL). Looped per id (mirroring
        ``LocalMediaReadingService.empty_media_trash``'s own per-item
        try/except loop) since the reading-scope service exposes no batch
        delete: one bad id can never abort the rest of the batch.

        On any success, the deleted ids are dropped from
        ``_local_source_records["media"]`` (list updates in place) and
        ``_local_source_counts["media"]`` is decremented by the number
        actually deleted (rail counts update in place, AC3). TASK-34000.32
        (ADR-067 amendment point 4): trashed and refused ids both leave the
        selection; a missing service refuses nothing, so the selection
        stays. An id answered ``already_trashed`` was another writer's: it
        is named and dropped, and kept off the receipt, the rail count and
        Undo (fix round 1, review minor 1). A full success exits select mode
        entirely -- the action the toolbar was armed for is done; any
        failure keeps select mode active and surfaces a quiet warning
        naming the failure count, mirroring
        ``_notify_library_media_delete_warning``'s single-item wording.

        task-4022 AC2: on any success, ``_library_media_delete_receipt_ids``
        is set to the succeeded subset, which the canvas renders as a
        "✓ deleted · N items" row with Undo/Dismiss
        (``handle_library_media_bulk_delete_undo`` /
        ``_undo_library_media_bulk_delete``) -- the confirm copy's promise
        that the action is reversible now has an actual affordance behind
        it, at the point of action, instead of silence.

        task-3020 AC1: ``_library_media_bulk_delete_in_flight`` (set
        synchronously by the caller before this coroutine was even
        scheduled) is cleared in a ``finally`` so a legitimate NEXT bulk
        delete is never left permanently blocked by this run, whether it
        succeeds, partially fails, or raises.

        Args:
            media_ids: The exact ids to delete, read by the caller BEFORE
                any recompose could change the live selection.
        """
        succeeded: list[str] = []
        # task-31220: set once the outcome is known -- non-empty only when a
        # "✓ deleted" receipt is what the user is left looking at.
        undo_focus = ""
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            delete_media_item = getattr(service, "delete_media_item", None)
            failed: list[str] = []
            refused: list[str] = []
            gone: list[str] = []
            if callable(delete_media_item):
                for media_id in media_ids:
                    try:
                        result = await self._run_library_service_call(
                            delete_media_item,
                            mode="local",
                            media_id=self._required_library_media_backing_id(media_id),
                            isolate_in_worker=True,
                        )
                    except Exception:
                        logger.warning(
                            "Failed to delete Library media item in bulk delete."
                        )
                        failed.append(media_id)
                        refused.append(media_id)
                        continue
                    # TASK-34000.32 fix round 1 (review minor 1): already in
                    # Trash means another writer trashed it after the
                    # confirm's read -- not this delete's to count or undo.
                    if isinstance(result, Mapping) and result.get("already_trashed"):
                        gone.append(media_id)
                    else:
                        succeeded.append(media_id)
            else:
                failed = list(media_ids)
            # TASK-34000.32 (ADR-067 amendment point 4, pre-flight P6): an
            # id the service refused is reported (the warning below) and
            # leaves the basket. "Service unavailable" refuses nothing, so
            # that path keeps the selection.
            self._media_state.row_selection.discard_all(refused)
            if gone:
                await self._drop_unresolved_library_media_selection(gone, action="Delete")

            if succeeded:
                # task-31943: ``succeeded`` holds canvas row ids
                # (``local:media:<backing>``), but the snapshot's own media
                # records key on the BACKING id -- so compared raw the two
                # never matched, and this prune silently kept every deleted
                # row in the sample while the count below dropped. Undo's
                # "already present, don't re-add (or re-count)" guard then
                # read a row that had never left, leaving the rail's
                # "Media N" stuck at the post-delete number after a restore.
                # Both spellings are matched: a record carrying the canvas
                # id is equally valid and equally this item.
                succeeded_ids = set(succeeded) | {
                    str(self._required_library_media_backing_id(media_id))
                    for media_id in succeeded
                }
                self._local_source_records["media"] = tuple(
                    record
                    for record in self._local_source_records.get("media", ())
                    if self._source_record_id(record) not in succeeded_ids
                )
                self._local_source_counts["media"] = max(
                    0, self._local_source_counts.get("media", 0) - len(succeeded)
                )
                # TASK-34000.32 (ADR-067 amendment): the basket spans pages
                # and the snapshot sample is not the list, so reconciling
                # against it dropped selected items that were never deleted.
                # A completed delete removes exactly what it trashed.
                self._media_state.row_selection.discard_all(succeeded)
                # task-32043: if the Reader was painting one of the just-
                # trashed items, clear it to its no-selection placeholder so
                # it stops showing an item the Items list beside it has
                # dropped. The delete receipt/Undo (set just below, in the list
                # view) is untouched, and a later Undo re-adds the row so it
                # opens normally again. ``getattr`` mirrors the single-item
                # delete's own guard so a fixture ``_media_state`` double
                # without a Reader session is a no-op here.
                reader = getattr(self._media_state, "reader_session", None)
                reader_id = (
                    None
                    if reader is None
                    else reader.selected_id
                    if reader.pending_request is not None
                    else reader.loaded_id
                )
                if (
                    reader_id
                    and not reader.external_detail
                    and reader_id in succeeded_ids
                ):
                    self._reset_library_media_reader_to_no_selection()

            # task-4022 AC2: the receipt for THIS action -- already cleared
            # at arm-time (``_arm_library_media_bulk_delete``), so
            # this always reflects only what just happened, never a stale
            # earlier batch.
            self._media_state.delete_receipt_ids = tuple(succeeded)
            # task-31220: a fresh receipt is a fresh claim -- never carry an
            # earlier Undo's failure copy onto it.
            self._media_state.delete_receipt_undo_failure = ""
            if succeeded and not failed:
                undo_focus = "#library-media-bulk-delete-undo"

            self._media_state.confirming_bulk_delete = False
            if failed:
                # task-3020 AC6's plural rule and ADR-067 amendment point 4's
                # "left the selection" clause live in the formatter.
                refused_titles = (
                    await self._library_media_item_titles(refused) if refused else ()
                )
                self._notify_library_media_delete_warning(
                    library_media_delete_failed_notice(
                        len(failed), len(media_ids), left=len(refused), titles=refused_titles
                    )
                )
            else:
                # Only a FULL success exits Select mode.
                self._media_state.select_mode = False
                self._media_state.row_selection.clear()

            if self.is_mounted:
                # A full screen recompose, not the canvas-scoped
                # ``_sync_library_canvas`` every other select-mode handler
                # above uses -- deliberately: AC3 requires the rail's "Media N"
                # count (built from ``_local_source_counts`` in
                # ``_build_library_shell_input``, just updated above) to update
                # in place too, and the canvas-scoped sync explicitly skips the
                # rail (see its own docstring). Mirrors
                # ``_delete_library_media_item``'s own tail for the same
                # reason; this is the one-shot completion of a rare, already
                # doubly-confirmed action, not a hot path the hot-path
                # recompose guidance is aimed at.
                self.refresh(recompose=True)
                # task-2856 AC1's convention (``_exit_library_media_
                # viewer``'s own tail): every "return to a list canvas"
                # exit re-focuses the list's first row so Up/Down/Enter
                # work immediately for a keyboard-only user -- the
                # confirm row's "Delete" button that had focus is gone
                # from the DOM after this recompose, so without this a
                # bulk delete would leave nothing focused at all (review
                # round 2). task-3020 AC3: now armed on EVERY completion
                # path, not just full success -- a partial (or total)
                # failure keeps Select mode active with only the failed
                # id(s) still checked, and ``_focus_library_list_entry``'s
                # task-3020 extension prefers the first STILL-CHECKED row
                # over the literal first row whenever Select mode holds a
                # non-empty selection, so this naturally lands on the row
                # the user needs to retry instead of a row they never
                # selected. On the full-success path the selection was
                # already cleared just above, so that extension is a
                # no-op there and behavior is unchanged from before.
                # task-31220: ...EXCEPT on the full-success path, which now
                # ends on a "✓ deleted" receipt. The confirmation the user
                # just answered promised "You can undo right away", so
                # Enter must undo: focus goes to that receipt's Undo
                # instead of a list row. A partial/total failure keeps the
                # rule above (the first still-checked row), because there
                # is no ✓ receipt to act on there.
                if undo_focus:
                    self.call_after_refresh(self._focus_library_control, undo_focus)
                else:
                    self._arm_library_list_entry_focus()
        finally:
            self._complete_library_media_mutation(
                remove_ids=tuple(succeeded), focus_identity=undo_focus
            )

    @on(Button.Pressed, "#library-media-bulk-delete-undo")
    def handle_library_media_bulk_delete_undo(self, event: Button.Pressed) -> None:
        """Restore every item named by the current bulk-delete receipt (task-4022 AC2).

        Reads the receipt's frozen id tuple synchronously (mirroring how
        the confirm button reads the selection before scheduling
        ``_delete_library_media_selection``) and hands off to a worker.

        P1 re-critique finding 3: guarded by the SAME
        ``_library_media_bulk_delete_in_flight`` flag and scheduled into
        the SAME exclusive worker ``group`` as the delete path, not a
        separate flag/group of its own -- a previous version used two
        independent flags reasoning that "Undo and a fresh bulk delete...
        could otherwise race on the same ids", which was backwards: two
        independent flags is exactly what let them race, since neither
        blocked the other and both mutate the same shared state
        (``_local_source_records["media"]``, ``_local_source_counts
        ["media"]``, ``_library_media_delete_receipt_ids``). Sharing one
        flag means a delete press while Undo is running (or vice versa) is
        refused outright rather than racing to completion in whichever
        order the two workers happen to finish.

        Args:
            event: Button press event emitted by the receipt row's "Undo".
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        media_ids = self._media_state.delete_receipt_ids
        if not media_ids:
            return
        self._claim_library_media_mutation(
            self._undo_library_media_bulk_delete(media_ids)
        )

    @on(Button.Pressed, "#library-media-bulk-delete-receipt-dismiss")
    def handle_library_media_bulk_delete_receipt_dismiss(
        self, event: Button.Pressed
    ) -> None:
        """Clear the bulk-delete receipt without restoring anything.

        Args:
            event: Button press event emitted by the receipt row's "Dismiss".
        """
        event.stop()
        self._media_state.delete_receipt_ids = ()
        # task-31220: Dismiss retires the WHOLE receipt, the failure copy
        # included -- otherwise the next receipt inherits a "✗ undo failed"
        # claim about a batch the user already dismissed.
        self._media_state.delete_receipt_undo_failure = ""
        _sync_library_canvas(self, "media")

    async def _undo_library_media_bulk_delete(self, media_ids: tuple[str, ...]) -> None:
        """Restore every item named by the bulk-delete receipt (task-4022 AC2).

        Mirrors ``_delete_library_media_selection``'s own per-id
        try/except loop through ``media_reading_scope_service``, calling
        ``restore_media_item`` (mode="local") instead of
        ``delete_media_item``. That service call is the same seam
        ``MediaDatabase.restore_from_trash`` is reached through everywhere
        else (never raw SQL), and returns the freshly restored row, which
        is inserted straight back into ``_local_source_records["media"]``
        -- no second DB round trip is needed to repopulate the list.

        On any success, ``_local_source_counts["media"]`` is incremented
        back up by the number actually restored (the rail's "Media N"
        count stays in step, symmetric with the delete path). A partial
        failure narrows the receipt down to just the still-failed ids (so
        Undo can be retried on them) rather than clearing it outright;
        full success clears it.

        Args:
            media_ids: The exact ids from the receipt being undone, read
                by the caller before any recompose could change it.
        """
        restored_items: list[Mapping[str, Any]] = []
        restored_selection: tuple[str, str] | None = None
        restored_outside_filter = False
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            restore_media_item = getattr(service, "restore_media_item", None)
            restored_records: list[Mapping[str, Any]] = []
            failed: list[str] = []
            # task-31220: the reader-facing reason for the FIRST failure,
            # through the same exception -> reason mapping the stale-page
            # Retry already uses -- one vocabulary, not two.
            failure_reason = ""
            if callable(restore_media_item):
                for media_id in media_ids:
                    try:
                        result = await self._run_library_service_call(
                            restore_media_item,
                            mode="local",
                            media_id=self._required_library_media_backing_id(media_id),
                            isolate_in_worker=True,
                        )
                        if isinstance(result, Mapping):
                            restored_records.append(result)
                            restored_items.append(
                                self._library_media_mutation_summary(media_id, result)
                            )
                        else:
                            # task-31982 AC#3: a restore that returned an
                            # unexpected shape (not a Mapping, no exception)
                            # committed nothing usable. Counting it as
                            # neither success nor failure let the receipt
                            # total drift and dropped the id from the
                            # retryable set -- it is a failure, mapped like
                            # the unavailable path so the count stays honest.
                            failed.append(media_id)
                            failure_reason = (
                                failure_reason or "restore returned no record"
                            )
                    except Exception as exc:
                        logger.warning(
                            "Failed to restore a Library media item in bulk-delete "
                            "undo (error_type={}).",
                            type(exc).__name__,
                        )
                        failed.append(media_id)
                        failure_reason = failure_reason or _retry_failure_reason(exc)
            else:
                # The one failure path with no exception to map.
                failed = list(media_ids)
                failure_reason = "restore is unavailable"

            if restored_records:
                existing_ids = {
                    self._source_record_id(record)
                    for record in self._local_source_records.get("media", ())
                }
                new_records = tuple(
                    record
                    for record in restored_records
                    if self._source_record_id(record) not in existing_ids
                )
                self._local_source_records["media"] = (
                    self._local_source_records.get("media", ()) + new_records
                )
                self._local_source_counts["media"] = self._local_source_counts.get(
                    "media", 0
                ) + len(new_records)

            self._media_state.delete_receipt_ids = tuple(failed)
            # task-31220: the receipt stops claiming success the moment its
            # own recovery failed -- "✗ undo failed · <n> of <m> · <reason>"
            # with "Retry undo" over exactly the ids still named above.
            self._media_state.delete_receipt_undo_failure = (
                f"{len(failed)} of {len(media_ids)} · {failure_reason}"
                if failed
                else ""
            )
            if failed:
                item_word = "item" if len(media_ids) == 1 else "items"
                self._notify_library_media_delete_warning(
                    f"Could not restore {len(failed)} of {len(media_ids)} {item_word}."
                )

            if len(media_ids) == 1 and len(restored_items) == 1:
                restored_item = restored_items[0]
                scope = self._library_media_browse_controller.applied_scope
                visible = bool(
                    scope is not None
                    and not scope.query
                    and (
                        scope.media_type is None
                        or restored_item["media_type"] == scope.media_type
                    )
                )
                if visible:
                    restored_id = str(restored_item["id"])
                    restored_selection = (
                        restored_id,
                        str(restored_item.get("title") or restored_id),
                    )
                else:
                    restored_outside_filter = True
        finally:
            self._complete_library_media_mutation(
                upsert_items=tuple(restored_items),
            )

        # Reconcile the restored summary into the controller before selection
        # or rendering. Otherwise a mounted refresh can rebuild Items from the
        # pre-Undo retained set and immediately erase the Reader selection.
        if restored_selection is not None:
            select_row = getattr(self, "_select_library_media_reader_row", None)
            if callable(select_row):
                select_row(*restored_selection, immediate=True)
        elif restored_outside_filter:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify("Restored outside the current filter.")

        if self.is_mounted:
            # Full recompose, mirroring ``_delete_library_media_selection``'s
            # own tail: the rail's "Media N" count just changed too, and the
            # canvas-scoped ``_sync_library_canvas`` deliberately skips the
            # rail.
            self.refresh(recompose=True)
            # The focused Undo control is destroyed on every completion path.
            # Arm Items focus only when no restored item has just claimed the
            # permanent Reader; that selection is the intentional recovery.
            if restored_selection is None:
                self._arm_library_list_entry_focus()

    def _library_media_backing_id(self, media_id: str) -> int | str:
        """Resolve a canonical list identity to the positive local backing id."""
        prefix = "local:media:"
        if media_id.startswith(prefix):
            raw = media_id[len(prefix) :]
            try:
                backing_id = int(raw)
            except ValueError:
                return media_id
            if backing_id > 0:
                return backing_id
        return media_id

    def _required_library_media_backing_id(self, media_id: str) -> int:
        """Return one positive local mutation id or fail before persistence."""
        if type(media_id) is not str:
            raise ValueError("Media mutation requires a positive backing id.")
        resolved = self._library_media_backing_id(media_id)
        if type(resolved) is int and resolved > 0:
            return resolved
        if type(resolved) is str and resolved.isdecimal() and int(resolved) > 0:
            return int(resolved)
        raise ValueError("Media mutation requires a positive backing id.")

    def _library_media_row_walk_leaves_dirty_form(self, key: str) -> bool:
        """Whether an Up/Down press from the focused media row would select
        another item than the Reader's while an authoring form is dirty
        (TASK-34000.22 fix round 1, M-6)."""
        target = _adjacent_library_list_row(self.focused, key)
        if target is None:
            return False
        if str(getattr(target, "media_id", "") or "") == str(
            self._media_state.selected_media_id or ""
        ):
            return False
        return bool(self._library_media_editor_dirty())

    @on(Button.Pressed, "#library-media-edit-save")
    def handle_library_media_edit_save(self, event: Button.Pressed) -> None:
        """Read the edit form's field values and hand the write off to a worker.

        Reads the four edit inputs directly (before any recompose removes
        them), splits the keywords input on commas, and defers the actual
        persistence to ``_save_library_media_edit`` -- a worker that mirrors
        how ``handle_library_media_row`` kicks off
        ``_refresh_library_media_detail`` for the initial detail fetch.

        Args:
            event: Button press event emitted by the edit form's "Save" action.
        """
        event.stop()
        self._save_library_media_edit_from_form()

    def _save_library_media_edit_from_form(self) -> None:
        """The metadata form's Save, event-free: the press and Ctrl+S share it
        (TASK-34000.40 N-33; TASK-34000.22 AC#7). The shared Media write
        interlock single-flights it; a refused press says so on the form
        (review M-4) instead of returning silently."""
        if self._media_state.bulk_delete_in_flight:
            viewer = self._mounted_library_media_viewer()
            if viewer is not None:
                viewer.show_form_status("edit", LIBRARY_MEDIA_CHANGE_IN_PROGRESS_COPY)
            return
        # TASK-34000.18: the form is prefilled from the Reader's item, so the
        # write targets that same item, not the list highlight.
        media_id = self._library_media_reader_target_id()
        if not media_id:
            self._media_state.editing = False
            self._media_state.edit_draft = None
            self.refresh(recompose=True)
            return
        try:
            title = self.query_one("#library-media-edit-title", Input).value
            author = self.query_one("#library-media-edit-author", Input).value
            url = self.query_one("#library-media-edit-url", Input).value
            keywords_raw = self.query_one("#library-media-edit-keywords", Input).value
        except (NoMatches, QueryError):
            self._media_state.editing = False
            self._media_state.edit_draft = None
            self.refresh(recompose=True)
            return
        # Validate/sanitize each user-entered field at the UI boundary before
        # it reaches the persistence service.
        title = self._sanitize_media_field(title, max_length=1000)
        author = self._sanitize_media_field(author, max_length=1000)
        url = self._sanitize_media_field(url, max_length=2000)
        keywords = [
            cleaned
            for item in keywords_raw.split(",")
            if (cleaned := self._sanitize_media_field(item, max_length=200).strip())
        ]
        self._claim_library_media_mutation(
            self._save_library_media_edit(
                media_id,
                title=title,
                author=author,
                url=url,
                keywords=keywords,
            )
        )

    async def _save_library_media_edit(
        self,
        media_id: str,
        *,
        title: str,
        author: str,
        url: str,
        keywords: list[str],
    ) -> None:
        """Persist metadata edits, then re-fetch detail and exit edit mode.

        Guards against a missing ``update_media_item`` service or a failed
        write by logging the failure and surfacing a quiet notice, but
        always re-fetches the current detail afterwards so the viewer never
        shows a stale/half-applied edit.

        Only the local backend's supported metadata fields (title, author,
        url, keywords) are sent -- notably ``version`` is NOT included.
        ``Client_Media_DB_v2.update_media_metadata`` performs its own
        optimistic-version check internally from the row it reads and takes
        no caller-supplied ``version`` argument, so omitting it here loses
        no locking guarantees while avoiding the local backend's metadata
        field allowlist rejecting the write outright.

        Args:
            media_id: The Library media item id being edited.
            title: New title field value.
            author: New author field value.
            url: New URL field value.
            keywords: New keywords, already split from the comma-separated
                edit input.
        """
        updated_item: Mapping[str, Any] | None = None
        committed = False
        # task-31220: the ``finally`` spans the WHOLE body, not just the
        # trailing detail re-fetch -- the unavailable-service notice above it
        # was outside the old guard, so a notify that raised (app teardown)
        # left the shared write interlock claimed with no way to release it.
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            update_media_item = getattr(service, "update_media_item", None)
            if callable(update_media_item):
                try:
                    await self._run_library_service_call(
                        update_media_item,
                        mode="local",
                        media_id=self._required_library_media_backing_id(media_id),
                        title=title,
                        author=author,
                        url=url,
                        keywords=keywords,
                        isolate_in_worker=True,
                    )
                    committed = True
                    # Keep the broad landing/rail cache in step; the exact
                    # Media page remains controller-owned.
                    self._patch_local_media_record(
                        media_id,
                        title=title,
                        author=author,
                        url=url,
                        keywords=keywords,
                    )
                    current = next(
                        (
                            item
                            for item in (
                                self._library_media_browse_controller.retained_items
                            )
                            if item["id"] == media_id
                        ),
                        None,
                    )
                    if current is not None:
                        updated_item = dict(current, title=title)
                except Exception:
                    logger.opt(exception=True).warning(
                        f"Failed to save Library media edit for {media_id!r}."
                    )
                    self._notify_library_media_edit_warning(
                        "Could not save media changes; showing the latest "
                        "saved version."
                    )
            else:
                self._notify_library_media_edit_warning("Media editing is unavailable.")
            self._media_state.editing = False
            # TASK-34000.22: the form closes on every outcome (the re-fetch
            # shows what is saved), so the draft goes with it.
            self._media_state.edit_draft = None
            await self._refresh_library_media_detail(media_id)
            # TASK-34000.32 (L-07, AC#2): ``media_id`` is the Reader's item
            # when the Save started (review M2), never a later read.
            self._return_library_media_form_focus_after_save("edit", media_id)
        finally:
            self._complete_library_media_mutation(
                committed=committed,
                upsert_items=(updated_item,) if updated_item is not None else (),
            )

    def _notify_library_media_edit_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed media-edit save.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")

    @on(Button.Pressed, "#library-media-delete")
    def handle_library_media_delete(self, event: Button.Pressed) -> None:
        """Enter the inline delete-confirmation state for the open media viewer.

        Deleting is destructive (it trashes the item), so the first press
        only swaps the normal action row for a "Delete" / "Cancel" confirm
        affordance; the actual service call only happens once the confirm
        button (``#library-media-delete-confirm``) is pressed.

        task-14901 (ADR-055): arming also supersedes any receipt still
        showing from an earlier delete (bulk or single) -- mirroring
        ``_arm_library_media_bulk_delete``'s arm-time clear, so a
        completed receipt always reflects only what just happened.

        Args:
            event: Button press event emitted by the viewer's "Delete" action.
        """
        event.stop()
        # TASK-34000.22 fix round 2 (R2-5): a destructive action on the item
        # being edited -- refused out loud while a form holds unsaved text
        # (a confirm armed over a dirty metadata form never even renders).
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        self._media_state.confirming_delete = True
        self._media_state.delete_receipt_ids = ()
        self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, "#library-media-delete-confirm")
    def handle_library_media_delete_confirm(self, event: Button.Pressed) -> None:
        """Hand the confirmed delete off to a worker that trashes the item.

        Reads the currently selected media id synchronously (before any
        recompose can clear it) and defers the actual service call and list
        mutation to ``_delete_library_media_item`` -- mirroring how
        ``handle_library_media_edit_save`` defers to
        ``_save_library_media_edit``.

        task-14901 (ADR-055): guarded by the SAME
        ``_library_media_bulk_delete_in_flight`` flag and scheduled into
        the SAME exclusive worker ``group`` as the bulk delete/Undo pair --
        this handler is the third mutator of the shared
        ``_local_source_records["media"]`` / ``_local_source_counts
        ["media"]`` / ``_library_media_delete_receipt_ids`` state, so it
        joins the one interlock (PR-1473's one-flag rule) instead of
        racing it. The flag is claimed BEFORE the worker is scheduled and
        only after the empty-id early-out, so a no-op press can never
        leave it stuck True.

        Args:
            event: Button press event emitted by the confirm affordance's
                "Delete" action.
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        # TASK-34000.18: the item the Reader shows, not the list highlight.
        media_id = self._library_media_reader_target_id()
        if not media_id:
            self._media_state.confirming_delete = False
            self.refresh(recompose=True)
            return
        self._claim_library_media_mutation(self._delete_library_media_item(media_id))

    async def _delete_library_media_item(self, media_id: str) -> None:
        """Trash the selected Library media item, then return to the list view.

        Guards against a missing ``delete_media_item`` service or a failed
        write by logging the failure and surfacing a quiet notice; either
        way the pending confirmation is dismissed afterwards so a failed
        delete never strands the viewer in the confirm state.

        On success, the deleted item is dropped from the cached
        ``_local_source_records["media"]`` snapshot (matched via
        ``_source_record_id``, the same id-key precedence ``study_source_items``
        uses) so the list view reflects the trash immediately, without
        waiting on a full snapshot re-fetch, and the canvas returns to its
        list view. task-3020 AC5: ``_local_source_counts["media"]`` is
        also decremented in place here, exactly like
        ``_delete_library_media_selection``'s bulk path already does --
        this single-item path never had that update, so the rail's
        "Media N" count stayed stale after a single-item delete even
        though the exact same recompose repaints it correctly after a
        bulk one.

        task-14901 (ADR-055): on success,
        ``_library_media_delete_receipt_ids`` is set to the one deleted
        id -- the list the viewer exits back to renders it as a
        "✓ deleted · 1 item" receipt with the SAME Undo/Dismiss
        affordances the bulk delete's receipt uses
        (``handle_library_media_bulk_delete_undo`` /
        ``_undo_library_media_bulk_delete``); single delete is one-item
        bulk, not a second reversibility story. The shared
        ``_library_media_bulk_delete_in_flight`` flag (claimed by the
        confirm handler before this coroutine was scheduled) is cleared
        in a ``finally``, mirroring ``_delete_library_media_selection``,
        so a failure can never leave delete/Undo permanently blocked.

        Args:
            media_id: The Library media item id to delete.
        """
        deleted = False
        controller = getattr(self, "_library_media_browse_controller", None)
        retained = getattr(controller, "retained_items", ())
        deleted_index = next(
            (
                index
                for index, item in enumerate(retained)
                if str(item["id"]) == media_id
            ),
            None,
        )
        adjacent = (
            retained[deleted_index + 1]
            if deleted_index is not None and deleted_index + 1 < len(retained)
            else retained[deleted_index - 1]
            if deleted_index is not None and deleted_index > 0
            else None
        )
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            delete_media_item = getattr(service, "delete_media_item", None)
            service_media_id = self._required_library_media_backing_id(media_id)
            if callable(delete_media_item):
                try:
                    await self._run_library_service_call(
                        delete_media_item,
                        mode="local",
                        media_id=service_media_id,
                        isolate_in_worker=True,
                    )
                    deleted = True
                except Exception:
                    logger.warning("Failed to delete a Library media item.")
                    self._notify_library_media_delete_warning(
                        "Could not delete this media item."
                    )
            else:
                self._notify_library_media_delete_warning(
                    "Media deletion is unavailable."
                )

            self._media_state.confirming_delete = False
            if deleted:
                self._local_source_records["media"] = tuple(
                    record
                    for record in self._local_source_records.get("media", ())
                    if self._source_record_id(record) != media_id
                )
                self._local_source_counts["media"] = max(
                    0, self._local_source_counts.get("media", 0) - 1
                )
                # TASK-34000.32 (pre-flight P6): a trashed item leaves the
                # basket, so a later bulk Delete cannot re-trash it.
                self._media_state.row_selection.discard_all((media_id,))
                # task-14901: the receipt for THIS action -- already
                # cleared at arm-time (``handle_library_media_delete``),
                # so it always reflects only what just happened.
                self._media_state.delete_receipt_ids = (media_id,)
                self._media_state.delete_receipt_undo_failure = ""
                self._media_state.detail = None
                self._media_state.composed_detail = None
                self._media_state.highlights = []
                self._media_state.editing_analysis = False
                self._media_state.saving_analysis = None  # see the field (N-6)
                self._media_state.analysis_draft = None
                self._close_library_media_find()
                self._media_state.content_mode = "raw"
                if adjacent is None:
                    self._media_state.selected_media_id = ""
                    session = getattr(self._media_state, "reader_session", None)
                    if session is None:
                        self._media_state.view = "list"
                    else:
                        self._media_state.reader_session = (
                            LibraryMediaReaderSessionState(
                                request_generation=session.request_generation + 1,
                                mode=session.mode,
                            )
                        )
                else:
                    self._select_library_media_reader_row(
                        str(adjacent["id"]),
                        str(adjacent.get("title") or adjacent["id"]),
                        immediate=True,
                        sync_surfaces=False,
                    )
            if self.is_mounted:
                self.refresh(recompose=True)
                if deleted and adjacent is None:
                    # task-2853 review round 2: this is exactly the "back to
                    # list from viewer" transition ``_exit_library_media_
                    # viewer`` established the entry-focus convention for
                    # (task-2856 AC1) -- it was simply missed when this method
                    # was written before that convention landed. Without it, a
                    # keyboard-only user who deletes the item they are viewing
                    # is left with nothing focused, the same gap the bulk
                    # delete's own completion tail fixes just above.
                    self._arm_library_list_entry_focus()
        finally:
            self._complete_library_media_mutation(
                remove_ids=(media_id,) if deleted else (),
            )

    def _notify_library_media_delete_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed media-delete attempt.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            # Literal: a bulk refusal names stored titles (fix round 2).
            notify(message, severity="warning", markup=False)

    # -- TASK-36952.3.3 movers (23), byte-for-byte, original file order --
    def _stop_library_media_selection_debounce(self) -> None:
        """Stop the media-selection settle timer without dispatching."""
        if self._media_state.selection_timer is not None:
            self._media_state.selection_timer.stop()
            self._media_state.selection_timer = None

    def _library_media_type_options(self) -> tuple[str | None, ...]:
        """Return the unfiltered sentinel plus every complete stored facet."""
        return (None, *self._library_media_browse_controller.type_options)

    def _sync_library_media_browse_state(self, focus_identity: str | None) -> None:
        """Project accepted Media page/facet state into the mounted list."""
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._media_state.view == "trash"
        ):
            return
        applied = self._library_media_browse_controller.applied_scope
        if applied is not None:
            self._media_state.type_filter = applied.media_type
        controller = self._library_media_browse_controller
        applied_selection_id = ""
        reader_was_reset = False
        if (
            applied is not None
            and not controller.loading
            and applied == controller.requested_scope
        ):
            page_ids = {str(item["id"]) for item in controller.retained_items}
            # TASK-34000.22 fix round 1 (I-2): while an authoring form holds
            # unsaved text the Reader's item is PINNED -- the list filters
            # as usual, but neither the typed query's select-first nor the
            # Clear's restore moves the Reader (the selection stays the
            # Reader's item; Task 1's hold paints no row when it is off the
            # page), and a 0-result page keeps the form instead of
            # resetting the Reader under it.
            reader_pinned = bool(self._library_media_editor_dirty())
            if applied.query and self._media_state.filter_select_first:
                if not reader_pinned:
                    self._media_state.selected_media_id = (
                        str(controller.retained_items[0]["id"])
                        if controller.retained_items
                        else ""
                    )
                    applied_selection_id = self._media_state.selected_media_id
                self._media_state.filter_select_first = False
            elif not applied.query:
                self._media_state.unfiltered_scope = applied
                if self._media_state.filter_restore_id:
                    if not reader_pinned:
                        self._media_state.selected_media_id = (
                            self._media_state.filter_restore_id
                            if self._media_state.filter_restore_id in page_ids
                            else str(controller.retained_items[0]["id"])
                            if controller.retained_items
                            else ""
                        )
                        applied_selection_id = self._media_state.selected_media_id
                    self._media_state.filter_restore_id = ""
            # task-32043: a settled page with NO visible rows -- a 0-result
            # filter -- must stop the Reader painting the item it still holds
            # (a filter WITH results already re-points the Reader at its first
            # match above via ``applied_selection_id``, and a non-empty page
            # the loaded item merely isn't on is a page turn, not a removal).
            if (
                not applied_selection_id
                and not reader_pinned
                and not controller.retained_items
                and not self._media_state.reader_session.external_detail
                and (
                    self._media_state.reader_session.selected_id
                    if self._media_state.reader_session.pending_request is not None
                    else self._media_state.reader_session.loaded_id
                )
            ):
                self._reset_library_media_reader_to_no_selection()
                reader_was_reset = True
                # Patch Reader placeholder, layout, and footer without recomposing filter.
                priority = self._media_state.reader_layout.priority_pane if self._media_state.reader_layout.items_open else "items"
                self._sync_library_media_reader_layout_from_shell(priority=priority)
                self._register_footer_shortcuts()
                if (viewer := self._mounted_library_media_viewer()) is not None:
                    self._sync_library_media_viewer_state(viewer)
        if (
            applied_selection_id
            and self._media_state.reader_session.selected_id != applied_selection_id
        ):
            selected_title = next(
                (
                    str(item.get("title") or applied_selection_id)
                    for item in controller.retained_items
                    if str(item["id"]) == applied_selection_id
                ),
                applied_selection_id,
            )
            self._select_library_media_reader_row(
                applied_selection_id,
                selected_title,
                immediate=False,
                sync_surfaces=False,
            )
        media_state = self._build_library_media_state()
        self._adopt_library_media_highlight(media_state)
        focused = self.focused
        focused_id = getattr(focused, "id", None)
        pager_selectors = {"#library-media-previous", "#library-media-next", "#library-media-retry"}
        pager_focus_ids = {
            "library-media-previous", "library-media-next",
            "library-media-retry", "library-media-type-filter",
        }
        pending_receipt = self._library_pending_list_entry_media_return
        exact_pending_return = bool(
            self._library_pending_list_entry_focus
            and focus_identity is None
            and self._library_media_return_candidate(pending_receipt)
        )
        if exact_pending_return:
            self._media_state.return_settlement = None
            if focused is not None and any(
                widget.id == "library-media-canvas" for widget in focused.ancestors
            ):
                self.set_focus(None)
                focused = focused_id = None
        pending_entry_focus_generation = (
            self._library_list_entry_focus_generation
            if (
                self._library_pending_list_entry_focus
                and focus_identity is None
                and not exact_pending_return
            )
            else None
        )
        focused_media_id = None
        restores_focused_control = False
        closing_chooser = (
            (focused_id == "library-media-type-choices" and not self._media_state.type_choices_visible)
            or (focused_id == "library-media-sort-choices" and not self._media_state.sort_choices_visible)
        )
        preserved_focus = False
        if (
            not exact_pending_return
            and pending_entry_focus_generation is None
            and not (reader_was_reset and focus_identity is None)
            and isinstance(focused_id, str) and focused_id
            and not closing_chooser
            and any(widget.id == "library-media-canvas" for widget in focused.ancestors)
            and not (focus_identity in pager_selectors and focused_id in pager_focus_ids)
        ):
            focus_identity = f"#{focused_id}"
            focused_media_id = getattr(focused, "media_id", None)
            restores_focused_control = True
            preserved_focus = True
        from . import library_media_focus_preservation as kept_focus  # lazy: ADR-097 payload
        focus_identity, focused_media_id, preserved_focus = kept_focus.resolve_preserved_media_row_focus(
            self, focused, focus_identity, focused_media_id, preserved_focus
        )
        if exact_pending_return:
            exact_generation = self._library_list_entry_focus_generation

            def arm_exact_return() -> None:
                if (
                    self._library_pending_list_entry_focus
                    and exact_generation == self._library_list_entry_focus_generation
                    and self._library_pending_list_entry_media_return is pending_receipt
                    and pending_receipt is not None
                ):
                    self._focus_library_list_entry_if_current(exact_generation)

            then = arm_exact_return
        elif pending_entry_focus_generation is not None:

            def focus_pending_entry() -> None:
                try:
                    self._focus_library_list_entry_if_current(
                        pending_entry_focus_generation
                    )
                finally:
                    self._library_notes_restoring_focus = False

            then = focus_pending_entry
        elif focus_identity in pager_selectors:
            then = partial(self._focus_library_media_page_control, focus_identity)
        elif focused_media_id:
            # The row's positional widget ID may name a different record after repaint.
            then = partial(kept_focus.restore_preserved_media_row, self, _media_row_by_id, focused_media_id, focus_identity, preserved_focus)
        elif focus_identity == "#library-media-row-0":

            def focus_first_row_or_arm_entry() -> None:
                # TASK-43528: the request was made by a rail press or a
                # deep-link Back and waited for this page. The user's own
                # key, click or wheel since then withdrew it, as it ends the
                # list entry: focus held on a live control stays there. Read
                # here, after the repaint, so an input that arrives while
                # the canvas repaints still counts. With nothing focused, or
                # a pane grip nobody chose, there is no move to override.
                # Not when this restores a first row that held focus: the
                # repaint removed that row and Textual's reset moved focus,
                # so what holds it now is not the user's choice.
                on_media_list = (
                    self.is_attached and self._media_state.view == "list"
                    and self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
                )
                if not restores_focused_control and (
                    not on_media_list
                    or (not self._media_state.first_row_landing_owed and self._library_focus_is_held())
                ):
                    return
                self._focus_library_control(focus_identity)
                if (
                    on_media_list and not controller.loading and not self._library_pending_list_entry_focus
                    and not self.query(".library-media-row") and not self._library_focus_is_held()
                ):
                    # TASK-43527: a settled page with no row has no row 0 to
                    # focus. When nothing holds focus (the entry gave up on a
                    # page later than its whole wait, TASK-43743, or a key
                    # ended it without moving focus), arm the entry again: it
                    # lands the page's recovery control and waits out a
                    # repaint replacing it. A focused pane grip is left
                    # alone: the user may have clicked it (TASK-42473).
                    self._arm_library_list_entry_focus()

            then = focus_first_row_or_arm_entry
        else:
            focus_fn = kept_focus.restore_preserved_media_control if preserved_focus else lambda o, s: o._focus_library_control(s)
            then = (lambda fn=focus_fn, sel=focus_identity: fn(self, sel)) if focus_identity else None
            if then is None and reader_was_reset:
                then = kept_focus.build_emptied_page_focus_callback(
                    self, controller, applied, focused, LIBRARY_ADAPTIVE_READER_GRIP_CLASS
                )
        if pending_entry_focus_generation is not None:
            # Canvas recompose temporarily drops DOM focus outside Media.
            # Treat that automatic fallback as part of this guarded restore;
            # keyboard and mouse input disarm the generation before callback.
            self._library_notes_restoring_focus = True
        # task-31635 (critique #5 item 12): the EMPTY Reader's placeholder is
        # derived from this controller's failure state, and the canvas sync
        # below only rebuilds the Items pane -- so without this a failed page
        # left ``READER_EMPTY_COPY`` standing beside the
        # recovery callout that says nothing could be loaded. Patched in
        # place (never a recompose): a loaded Reader must not re-parse its
        # document because the list beside it failed.
        viewer = self._mounted_library_media_viewer()
        if viewer is not None:
            viewer.sync_list_failed(self._library_media_list_unselectable())
        # TASK-45086: the armed entry's re-request does nothing once the
        # entry is disarmed, so it joins a follow-up already queued (a page
        # result's first-row restore) and never takes its place.
        synced_media_canvas = _sync_library_canvas(
            self,
            "media",
            then=then,
            then_composes=pending_entry_focus_generation is not None,
        )
        if not synced_media_canvas and pending_entry_focus_generation is not None:
            # Projection-suppressed and failed targeted syncs do not run the
            # queued callback (the media-trash path below releases the same
            # guards for exactly that reason). Without this release,
            # ``_library_notes_restoring_focus`` -- armed just above because
            # the recompose temporarily drops DOM focus outside Media --
            # stays True forever, and every later ``on_descendant_focus``
            # classifies as programmatic, which suppresses Media row
            # selection entirely: arrow-keying the Items list then selects
            # nothing at all (TASK-32171's intermittent failure; the varying
            # input was whether this one sync was suppressed).
            self._library_notes_restoring_focus = False
            self._library_notes_programmatic_focus_target = None

    def _request_library_media_browse(
        self,
        scope: MediaBrowseScope,
        *,
        focus_identity: str | None,
    ) -> Any | None:
        # TASK-43528: a first-row request waits on its page. It is owed until
        # the user's own input withdraws it; a newer request replaces it.
        self._media_state.first_row_landing_owed = (
            focus_identity == "#library-media-row-0"
        )
        return self._library_media_browse_controller.request(
            scope, focus_identity=focus_identity
        )

    def _stop_library_media_filter_timer(self) -> None:
        if self._media_state.filter_timer is not None:
            self._media_state.filter_timer.stop()
            self._media_state.filter_timer = None

    def _clear_library_media_selection_for_scope_change(self) -> None:
        """Retire what a scope change invalidates; the selection stays.

        TASK-34000.32 (ADR-067 amendment 2026-12-11): a Media selection is
        a cross-page basket -- paging, sort, type and query changes neither
        clear it nor leave select mode, and "Selection cleared." is retired.
        (The name predates the amendment; the wiring census pins it.)
        Still retired here: the Reader's hold on the list highlight unless a
        form is dirty (TASK-34000.18 / .22), an armed bulk-delete
        confirmation (its page is gone; re-arming is one press, Review
        Focus 4) and the armed Skip/Overwrite choice (a pending action over
        ids the user can no longer see, final review I-1/M-3).
        """
        # A scope change retires any row focus a loading recompose preserved.
        self._media_state.clear_pending_row_focus()
        if not self._library_media_editor_dirty():
            self._media_state.highlight_held_by_reader = False
        self._media_state.confirming_bulk_delete = False
        self._media_state.analyze_choice = None

    def _request_library_media_type(
        self, media_type: str | None, *, focus_identity: str | None
    ) -> Any | None:
        """Request page one after changing only the applied Media type scope."""
        self._clear_library_media_selection_for_scope_change()
        applied = self._library_media_browse_controller.mutation_refresh_scope
        return self._request_library_media_browse(
            dataclasses.replace(applied, media_type=media_type, page=1),
            focus_identity=focus_identity,
        )

    @on(Button.Pressed, "#library-media-type-filter")
    def handle_library_media_type_filter_pressed(self, event: Button.Pressed) -> None:
        """Open (or close) the media type chooser's direct-pick strip.

        task-14902: the per-press cycle retired -- pressing the chooser now
        swaps the browse toolbar row for a one-row strip of every
        ``type_options`` value (the Notes Sort pattern), and the pick
        handler below applies the exact chosen value. Inert while the
        bulk-delete confirmation is armed: task-2853 AC3's rule -- nothing
        may drift the list state under an armed confirm.

        Args:
            event: Button press event emitted by the media type chooser.
        """
        event.stop()
        if (
            self._media_state.bulk_delete_in_flight
            or self._media_state.confirming_bulk_delete
        ):
            return
        # Mutually exclusive with the sort chooser (task-28013): one strip
        # replaces the toolbar row at a time.
        self._media_state.sort_choices_visible = False
        self._media_state.type_choices_visible = (
            not self._media_state.type_choices_visible
        )

        def focus_open_strip() -> None:
            self._focus_library_control("#library-media-type-choices")

        def focus_opener() -> None:
            self._focus_library_control("#library-media-type-filter")

        _sync_library_canvas(
            self,
            "media",
            then=(
                focus_open_strip
                if self._media_state.type_choices_visible
                else focus_opener
            ),
        )

    @on(OptionList.OptionSelected, "#library-media-type-choices")
    def handle_library_media_type_choice(
        self, event: OptionList.OptionSelected
    ) -> None:
        """Apply the exact media type carried by one chooser option.

        Args:
            event: Selection event emitted by the bounded type chooser.
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        requested = getattr(event.option, "choice_value", None)
        if requested is not None and type(requested) is not str:
            return
        self._media_state.type_choices_visible = False
        clear_closed_chooser_focus(self, "library-media-type-choices")
        type_options = self._library_media_type_options()
        if requested in type_options and requested != self._media_state.type_filter:
            self._media_state.type_filter = requested
            self._request_library_media_type(
                requested,
                focus_identity="#library-media-type-filter",
            )
            return
        _sync_library_canvas(
            self,
            "media",
            then=lambda: self._focus_library_control("#library-media-type-filter"),
        )

    @on(Button.Pressed, "#library-media-empty-import")
    async def handle_library_media_empty_import(self, event: Button.Pressed) -> None:
        """Open the existing Library Import destination from a true empty page."""
        event.stop()
        await self._select_library_rail_row(LIBRARY_ROW_INGEST_MEDIA)

    @on(Button.Pressed, "#library-media-empty-clear-type")
    def handle_library_media_empty_clear_type(self, event: Button.Pressed) -> None:
        """Recover a filtered-empty Media page without changing its other scope."""
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        self._request_library_media_type(
            None,
            focus_identity="#library-media-empty-clear-type",
        )

    @on(Button.Pressed, ".library-media-row")
    def handle_library_media_row(self, event: Button.Pressed) -> None:
        """Select mode: toggle the row's checkbox. Normal mode: open the viewer.

        In select mode, a row press toggles that row's id in
        ``_library_media_row_selection`` and patches the row's marker, the
        "N selected" Static, and export-selected's/delete-selected's
        disabled state in place (task-252 Tier 1, extended by task-2853)
        -- it never opens the full Library media viewer while in select
        mode. While the bulk-delete confirmation is showing
        (``_library_media_confirming_bulk_delete``), row presses are
        ignored outright: the confirm copy already named a count, and
        letting the selection drift underneath it would silently delete a
        different set than what was confirmed (task-2853 AC3). Outside
        select mode, behavior is unchanged: switches the media canvas from
        its list view to the in-canvas viewer (a widget-class swap to
        ``LibraryMediaViewer``, not this canvas -- out of the Tier 2
        sync_state scope), clears any stale detail, and kicks the async
        detail fetch (``_refresh_library_media_detail``); the viewer
        renders a loading line until that worker stores the fetched detail
        and recomposes.

        Args:
            event: Button press event emitted by a media row button.
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        media_id = str(getattr(event.button, "media_id", "") or "")
        if self._media_state.select_mode:
            if self._media_state.confirming_bulk_delete:
                return
            self._media_state.row_selection.toggle(media_id)
            _apply_library_row_toggle(self, "media", event.button, media_id)
            return
        # TASK-34000.22: opening a row (this one included) resets both
        # authoring forms, so a form holding unsaved text refuses the press
        # and says why. The click already moved focus onto the row; the
        # queued ``DescendantFocus`` that follows reaches the select seam,
        # whose own guard refuses it quietly, so this one click speaks once.
        if self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            return
        # task-31273: an explicit row open wins over a pending auto-resume.
        self._cancel_pending_review_set_resume()
        if list_holds_the_stage(self._media_state.reader_layout):
            self._arm_stage_pick_landing("media", media_id)
        self._open_library_media_viewer(media_id)

    @on(Button.Pressed, "#library-media-select-toggle")
    def handle_library_media_select_toggle(self, event: Button.Pressed) -> None:
        """Enter/exit media select mode; clears the selection set (both on enter and exit).

        Exiting states the discard explicitly when the selection being
        cleared was non-empty (task-2853 AC4) -- the UAT's "Done discards
        the selection [silently]" finding.
        """
        event.stop()
        self._toggle_library_media_select_mode()

    def _toggle_library_media_select_mode(self) -> None:
        """Enter/exit media select mode (shared by the button and the key).

        task-28012: the "s" binding reuses this exact seam so the keyboard
        and the "Select"/"Done" button can never drift.
        """
        if self._media_state.bulk_delete_in_flight:
            return
        if self._media_state.select_mode:
            self._exit_library_media_select_mode(announce_discard=True)
            # task-31272 review: re-register the footer once the rows are
            # back. Leaving select mode beside the three-pane Reader put
            # the Reader's own set back, and its ] / [ chips derive from
            # the mounted rows -- registered mid-swap they read as absent
            # while the keys themselves still worked (live-verified).
            _sync_library_canvas(self, "media", then=self._register_footer_shortcuts)
            return
        cancel_settlement = getattr(
            self, "_cancel_library_media_selection_settlement", None
        )
        if callable(cancel_settlement):
            cancel_settlement()
        self._media_state.select_mode = True
        self._media_state.row_selection.clear()
        # task-4022: a fresh Select session starts clean -- a receipt
        # from a previous, unrelated bulk delete shouldn't linger
        # underneath a new one.
        self._media_state.delete_receipt_ids = ()
        # task-31271 seam (b): the footer starts advertising "space toggle
        # selection" the instant this flips, so focus has to be ON a row
        # for that to be true. Live, focus sat on the Library pane grip and
        # the first Space collapsed the pane instead (critique #4, A cap
        # 31->32, B cap_69). Entry only -- exit keeps the user's focus.
        #
        # task-31631 AC#1: the ARMED list-entry seam, not the one-shot
        # ``_focus_library_media_items_pane``. Both land on a row when the
        # rows this sync mounts are the last word, but they are not: any of
        # the screen's background workers ending in its own
        # ``refresh(recompose=True)`` rebuilds the row Buttons underneath,
        # and a one-shot focus dies with the widget it was set on
        # (reproduced at 235x52 and 100x30 -- ``screen.focused`` is None
        # after that recompose, which is critique #5's "F6, Down and Space
        # all no-op with no focus painted anywhere"). ``_arm_...`` re-requests
        # the row on every recompose while armed, and disarms itself the
        # moment the user moves focus. It also prefers the first STILL-CHECKED
        # row over the literal first row, which is what select mode wants.
        _sync_library_canvas(self, "media", then=self._arm_library_list_entry_focus)

    def _library_media_select_enter_available(self) -> bool:
        """Whether ENTERING media Select mode is offered (task-28012).

        Qodo #2309: the keyboard "s" must obey the same availability as the
        Select button, which is disabled with no rows or on a stale page.
        Exiting an active selection stays possible regardless (the caller
        gates that), so this covers entry only. State-level (controller
        freshness + retained rows), never presentation labels.

        Returns:
            True when a fresh page with at least one row is showing.
        """
        controller = self._library_media_browse_controller
        if controller.freshness == "stale":
            return False
        return bool(controller.retained_items)

    def action_library_media_toggle_row_selection(self) -> None:
        """Keyboard Space: toggle the focused media row's selection (task-28012).

        A no-op outside select mode, on a stale page, while a bulk-delete
        confirm is armed (task-2853 AC3), or when focus is not on a media
        row. Mirrors the select-mode branch of ``handle_library_media_row``
        but acts on the focused row rather than a pressed button, so
        keyboard-only users can build a selection without a mouse.
        task-31271 seam (b): these guards used to live in ``check_action``,
        where a False let Space fall through to the focused widget (the
        pane grip collapsed the Library pane under a footer promising
        "toggle selection"). They are no-ops here instead, so in select
        mode Space always means the selection and nothing else.
        """
        if not self._media_state.select_mode:
            return
        if self._library_media_browse_controller.freshness == "stale":
            return
        if self._media_state.confirming_bulk_delete:
            return
        if self._media_state.bulk_delete_in_flight:
            return
        focused = self.focused
        if focused is None or not focused.has_class("library-media-row"):
            return
        media_id = str(getattr(focused, "media_id", "") or "")
        if not media_id:
            return
        self._media_state.row_selection.toggle(media_id)
        _apply_library_row_toggle(self, "media", focused, media_id)

    def _exit_library_media_select_mode(self, *, announce_discard: bool) -> None:
        """Leave media Select mode: clear the selection and any pending
        bulk-delete confirmation (task-2853 AC4).

        Shared by every path that leaves select mode -- the "Done" toggle
        and a bulk action that runs -- so neither can strand
        ``_library_media_confirming_bulk_delete`` in a stale ``True``
        state. (TASK-34000.32: a scope change no longer leaves select mode;
        see ``_clear_library_media_selection_for_scope_change``.) Announces
        the discard ("copy states it", AC4) only when ``announce_discard``
        and the selection being cleared is non-empty; an already-empty
        selection has nothing to discard.

        (final review, I-1/M-3) It is also the one invalidation boundary
        for the armed Skip/Overwrite choice. That card is a PENDING action
        over a snapshot of ids, armed AFTER select mode already exited, so
        nothing used to retire it: it survived re-entering and leaving
        select mode, a filter change and a page change, still offering
        "Overwrite" over ids the user could no longer see. A scope change
        retires it in ``_clear_library_media_selection_for_scope_change``.

        Args:
            announce_discard: Whether to surface the "Selection discarded"
                notice for a non-empty selection.
        """
        discarded = self._media_state.row_selection.count
        if announce_discard and discarded:
            self._notify_library_media_selection_discarded(discarded)
        self._media_state.select_mode = False
        self._media_state.confirming_bulk_delete = False
        self._media_state.analyze_choice = None
        # TASK-34000.32 (L-19): the Keywords… chooser does not outlive select
        # mode or a Media write.
        self._media_state.keyword_choices_visible = False
        self._media_state.row_selection.clear()

    def _notify_library_media_selection_discarded(self, count: int) -> None:
        """Quiet notice for leaving Select mode without acting (task-2853 AC4).

        Args:
            count: Number of items that were selected and are being
                discarded; only called for a non-zero count.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            item_word = "item" if count == 1 else "items"
            notify(
                f"Selection discarded ({count} {item_word}).",
                severity="information",
            )

    def _library_media_list_unselectable(self) -> bool:
        """Whether the Media list load failed leaving NOTHING to select.

        task-31635 (critique #5 item 12), fix round 1: ``controller.failure``
        alone is too broad. A page failure RETAINS the rows it already
        applied (``retained_items``) and a facet-only failure never touches
        them at all -- in both states the rows stay painted, enabled, and
        pressable, so telling the reader nothing could be loaded is simply
        wrong. The critique's case is the first load failing with an empty
        list behind it.

        Returns:
            True when the browse controller carries a failure AND no rows
            survive to be selected.
        """
        controller = self._library_media_browse_controller
        return controller.failure is not None and not controller.retained_items

    @on(Button.Pressed, "#library-media-take-note")
    def handle_library_media_take_note(self, event: Button.Pressed) -> None:
        """Take a note from the open document (TASK-34000.25).

        Args:
            event: The Reader toolbar's Note button press.
        """
        event.stop()
        self.action_library_media_take_note()

    def action_library_media_take_note(self) -> None:
        """``n`` in the Reader: the same gesture as the Note button."""
        if not self.check_action("library_media_take_note", ()):
            return
        self.run_worker(
            self._take_library_media_note(),
            exclusive=True,
            group="library_rail_row_switch",
        )

    async def _take_library_media_note(self) -> None:
        """Open a new note that names the open document, keeping the Reader.

        TASK-34000.25 (reading-desk design §4.1, §5.1): the note is created
        where New note puts notes today -- the Create route's own guards
        (File Notes flush, source normalization, the Notes session's exit
        flush, each of which may REFUSE and leave the row where it was) run
        first, exactly as ``action_library_notes_new`` does -- titled after
        the document, its first line ``[<title>](media://<uuid>)``, the
        caret on the line after it. The Reader is left as it is: the rail
        seam keeps a settled local item across the switch, and the reading
        position is captured here before the pane changes hands, so rail
        Media returns to the same item, tab and offset.

        The link names ``Media.uuid`` and nothing else: an item whose detail
        carries no uuid is refused with a visible reason rather than linked
        by a device-local integer id that would read as portable.
        """
        # Deferred: a pure module the boot path never needs (ADR-097).
        from tldw_chatbook.Library.library_media_source_link import (
            MEDIA_SOURCE_UNTITLED_TITLE,
            MediaSourceLinkError,
            media_source_line,
        )

        detail = self._media_state.detail
        if not isinstance(detail, Mapping):
            return
        session = self._media_state.reader_session
        title = " ".join(
            str(detail.get("title") or session.selected_title or "").split()
        )
        try:
            source_line = media_source_line(title, detail.get("uuid"))
        except MediaSourceLinkError as exc:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(f"Could not take a note: {exc}", severity="warning")
            return
        # Reading position is captured by the rail seam (keep_media_reader).
        await self._select_library_rail_row(LIBRARY_ROW_CREATE_NOTE)
        if self._library_selected_row_id != LIBRARY_ROW_CREATE_NOTE:
            # A retained note's exit flush refused (validation, conflict, a
            # failed write). Its status lives on the Notes editor, which is
            # not on screen here, so say why `n` did nothing (review M-2).
            if callable(notify := getattr(self.app_instance, "notify", None)):
                status = self._notes_controller._library_note_status_line()
                notify(f"Finish the open note first — {status}", severity="warning")
            return
        self._notes_state.shortcut_status = (
            f"Note from {title} — Media keeps your place"
        )
        # The same fallback the source line's link text uses: one name for
        # an untitled document, in the title and in the first line.
        self._start_library_note_from_media_source(
            title=title or MEDIA_SOURCE_UNTITLED_TITLE,
            content=source_line + "\n\n",
        )

    def _start_library_note_from_media_source(
        self, *, title: str, content: str
    ) -> None:
        return self._notes_controller._start_library_note_from_media_source(
            title=title, content=content
        )

    # -- TASK-36952.3.4 movers (19), byte-for-byte, original file order --
    @staticmethod
    def _validated_library_media_trash_restore_summary(
        result: Any,
        *,
        media_id: int,
    ) -> Mapping[str, Any] | None:
        """Validate a restore response and retain only its bounded summary."""
        if not isinstance(result, Mapping):
            return None
        if "ok" in result and result.get("ok") is not True:
            return None
        restored_id = result.get("id")
        deleted = result.get("deleted")
        is_trash = result.get("is_trash")
        title = result.get("title")
        media_type = result.get("type")
        if (
            type(restored_id) is not int
            or restored_id != media_id
            or type(deleted) is not int
            or deleted != 0
            or type(is_trash) is not int
            or is_trash != 0
            or type(title) is not str
            or type(media_type) is not str
        ):
            return None
        return {
            "id": restored_id,
            "title": title.strip() or "Untitled",
            "type": media_type.strip() or None,
            "deleted": deleted,
            "is_trash": is_trash,
        }

    def _library_media_trash_retry_visible(self) -> bool:
        """Return whether the displayed status owns a browse retry target."""
        state = self._library_media_trash_browse_controller.state
        if self._media_state.trash_input_error or state.loading:
            return False
        if state.failed_scope is not None:
            return bool(state.error_copy or state.stale_copy)
        return state.freshness == "stale" and bool(state.stale_copy)

    def _build_library_media_trash_state(self) -> LibraryMediaTrashState:
        """Adapt the controller-owned exact page to the pre-Task-5 canvas."""
        state = self._library_media_trash_browse_controller.state
        applied = state.applied_result
        records: tuple[Mapping[str, Any], ...] | None = state.retained_items
        if applied is None and state.loading:
            records = None
        total = (
            applied.total
            if applied is not None and state.freshness == "fresh"
            else len(state.retained_items)
        )
        error = self._media_state.trash_input_error
        if not error:
            error = state.error_copy or state.stale_copy
            if error and self._library_media_trash_retry_visible():
                error = f"{error.rstrip('.')} · Retry"
                if state.committed_notice:
                    error = f"{state.committed_notice} {error}"
        presentation = build_library_media_trash_state(
            records,
            total=total,
            selected_id=state.selected_id,
            loading=state.loading,
            error=error,
            notice=state.committed_notice,
        )
        if not state.selected_id and presentation.selected_id:
            presentation = dataclasses.replace(
                presentation,
                rows=tuple(
                    dataclasses.replace(row, selected=False)
                    for row in presentation.rows
                ),
                selected_id="",
            )
        return presentation

    def _library_media_trash_action_disabled_reason(self) -> str:
        """Why the Trash row actions cannot run right now, or "".

        One predicate, read by the Restore / Delete-forever buttons' F-018
        tooltips, by the ``r``/``x`` bindings' ``check_action`` gate, and
        by the footer chips that advertise them (task-31635 item 3) -- so a
        key can never fire where its button is disabled, and the footer can
        never advertise a key that would no-op.

        Returns:
            The blocking reason in user language, or "" when both actions
            are genuinely pressable.
        """
        state = self._library_media_trash_browse_controller.state
        if (
            state.loading
            or state.mutation_pending
            or self._media_state.bulk_delete_in_flight
        ):
            return "Trash is refreshing."
        if state.freshness != "fresh":
            return "Refresh Trash before changing this item."
        if not state.selected_id:
            return "Select a Trash item first."
        return ""

    def _library_media_trash_actions_live(self) -> bool:
        """Whether the Trash view's row actions are on screen and pressable."""
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            # (wave-7 merge) receiver swap only -- dev wrote
            # ``getattr(self, "_library_media_view", _MEDIA_VIEW_LIST)``; the
            # getattr SHAPE is preserved (matching this file's own retargeted
            # site at the compact-media check) because the default is what
            # keeps a fixture-built ``_media_state`` double working.
            or getattr(self._media_state, "view", _MEDIA_VIEW_LIST) != "trash"
        ):
            return False
        # The confirmation replaces the whole action row with Cancel /
        # Delete permanently, so neither key has a control to stand for.
        if self._library_media_trash_browse_controller.state.confirmation_target:
            return False
        return not self._library_media_trash_action_disabled_reason()

    def _sync_library_media_trash_state(self, focus_identity: str | None) -> None:
        """Publish one current Trash state without remounting another route."""
        if (
            self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._media_state.view != "trash"
        ):
            return
        state = self._library_media_trash_browse_controller.state
        focus_generation = getattr(self._notes_state, "focus_intent_generation", 0)
        authority_generation = getattr(
            self._media_state,
            "trash_focus_authority_generation",
            focus_generation,
        )
        # Lazy: ADR-097 payload.
        from .library_media_focus_preservation import (
            count_trash_user_focus,
            wanted_trash_focus,
        )

        newer_focus_identity = None
        if focus_generation != authority_generation and (
            # A new request claims focus; a refresh on return (None) does not.
            not state.loading
            or focus_identity is None
        ):
            newer_focus_identity = wanted_trash_focus(
                self._media_state, focus_generation
            )
        if focus_identity is None:  # not a request's own target: its claim is over
            self._media_state.trash_request_owns_focus = False
        elif state.loading:
            # Only a new request claims: its result comes back with the same
            # identity, and must not outrank what the user pressed meanwhile.
            self._media_state.trash_focus_authority_generation = focus_generation
            self._media_state.trash_focus_identity = focus_identity
            self._media_state.trash_request_owns_focus = True
        if self._library_media_trash_retry_visible():
            # As the failure arrives, unless the user pressed something meanwhile.
            if focus_identity and self._media_state.trash_request_owns_focus:
                self._media_state.trash_focus_identity = "#library-media-trash-retry"
        elif (
            not state.loading
            and state.freshness == "fresh"
            and not state.error_copy
            and self._media_state.trash_focus_identity == "#library-media-trash-retry"
        ):
            self._media_state.trash_focus_identity = {
                "entry": "#library-media-trash-row-0",
                "search": "#library-media-trash-search",
                "type": "#library-media-trash-type-filter",
                "previous": "#library-media-trash-previous",
                "next": "#library-media-trash-next",
                "retry": "#library-media-trash-back",
                "mutation": "#library-media-trash-row-0",
            }[state.request_origin]
        if newer_focus_identity is not None:
            # A real Tab/click during the request supersedes its older landing
            # intent. Preserve that semantic control through this recompose and
            # reacquire the newly mounted instance after paint.
            self._media_state.trash_focus_identity = newer_focus_identity
            self._media_state.trash_focus_authority_generation = focus_generation
        # After every claim above, so a move the screen has not counted yet
        # outranks them.
        count_trash_user_focus(getattr(self, "focused", None))
        # Child teardown may temporarily move focus to a retained pane grip.
        # Mark only that recompose interval as programmatic; the queued
        # callback clears it before yielding through paint, so a real Tab in
        # the request interval still supersedes this semantic intent.
        self._library_notes_restoring_focus = True
        synced = _sync_library_canvas(
            self,
            "media-trash",
            then=self._focus_library_media_trash_intent,
        )
        if not synced:
            # Projection-suppressed and failed targeted syncs do not run the
            # queued callback. Release both one-shot focus guards immediately
            # so the next real Tab/click advances user authority.
            self._library_notes_restoring_focus = False
            self._library_notes_programmatic_focus_target = None

    def _library_media_trash_focus_selectors(self, identity: str) -> tuple[str, ...]:
        """Return deterministic fallbacks for one semantic Trash identity."""
        selectors = [identity]
        if identity.startswith("#library-media-trash-row-"):
            try:
                page_index = int(identity.rsplit("-", 1)[1])
            except ValueError:
                page_index = 0
            if page_index > 0:
                selectors.append(f"#library-media-trash-row-{page_index - 1}")
            # Retry is mounted only after a failure; with no rows it is the way on.
            selectors.extend(
                ("#library-media-trash-retry", "#library-media-trash-back")
            )
        elif identity == "#library-media-trash-next":
            selectors.extend(
                ("#library-media-trash-previous", "#library-media-trash-back")
            )
        elif identity == "#library-media-trash-previous":
            selectors.extend(("#library-media-trash-next", "#library-media-trash-back"))
        elif identity == "#library-media-trash-type-choices":
            selectors.extend(
                ("#library-media-trash-type-filter", "#library-media-trash-back")
            )
        else:
            selectors.append("#library-media-trash-back")
        return tuple(dict.fromkeys(selectors))

    @on(Button.Pressed, "#library-media-trash-open")
    def handle_library_media_trash_open(self, event: Button.Pressed) -> None:
        """Capture normal Media identity and enter independent Trash page 1."""
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        self._media_state.trash_return = self._capture_library_media_trash_return()
        self._disarm_library_media_return_for_route_change()
        self._exit_library_media_select_mode(announce_discard=True)
        self._media_state.delete_receipt_ids = ()
        self._media_state.type_choices_visible = False
        self._media_state.trash_query_draft = ""
        self._media_state.trash_input_error = ""
        self._media_state.trash_type_choices_visible = False
        self._media_state.trash_focus_identity = "#library-media-trash-row-0"
        self._media_state.trash_focus_authority_generation = (
            self._notes_state.focus_intent_generation
        )
        controller = self._library_media_trash_browse_controller
        controller.invalidate()
        controller.state = MediaTrashBrowseState()
        self._media_state.view = "trash"
        self.refresh(recompose=True)
        controller.request(
            MediaTrashScope(),
            origin="entry",
            focus_identity="#library-media-trash-row-0",
        )

    @on(Button.Pressed, ".library-media-trash-row")
    def handle_library_media_trash_row(self, event: Button.Pressed) -> None:
        """Select the pressed trash row (leading "▸ " marker moves to it).

        Args:
            event: Button press event emitted by a trash row button.
        """
        event.stop()
        media_id = str(getattr(event.button, "media_id", "") or "")
        if not media_id:
            return
        button_id = getattr(event.button, "id", None)
        if button_id:
            self._media_state.trash_focus_identity = f"#{button_id}"
            self._media_state.trash_focus_authority_generation = (
                self._notes_state.focus_intent_generation
            )
        self._library_media_trash_browse_controller.select(media_id)

    @on(Button.Pressed, "#library-media-trash-back")
    def handle_library_media_trash_back(self, event: Button.Pressed) -> None:
        """Return from the Trash view to the media list.

        Args:
            event: Button press event emitted by the "‹ Media" action.
        """
        event.stop()
        if (
            getattr(
                self._library_media_trash_browse_controller.state,
                "confirmation_target",
                None,
            )
            is not None
        ):
            self._cancel_library_media_trash_delete_confirmation()
            return
        self._exit_library_media_trash()

    def _exit_library_media_trash(self) -> None:
        """Fence Trash work, leave it, and reuse guarded Media list return."""
        controller = self._library_media_trash_browse_controller
        if bool(getattr(controller.state, "mutation_pending", False)):
            return
        controller.invalidate()
        self._media_state.view = "list"
        controller.state = MediaTrashBrowseState()
        self._media_state.trash_query_draft = ""
        self._media_state.trash_input_error = ""
        self._media_state.trash_type_choices_visible = False
        self._media_state.trash_focus_identity = "#library-media-trash-row-0"
        media_return = self._media_state.trash_return
        self._media_state.trash_return = None
        if self._library_media_return_candidate(media_return):
            # The Trash Back control is leaving the tree. Do not let Textual
            # choose a replacement descendant before settlement owns focus.
            self.set_focus(None)
        self.call_next(self._apply_library_media_list_return, media_return)

    def _press_library_media_trash_action(self, selector: str) -> None:
        """Route a Trash accelerator through its own button (task-31635).

        Pressing the control rather than re-entering its handler keeps one
        implementation of each action -- including ``Button.press``'s own
        refusal to fire while the button is disabled, which is the second
        guard behind ``check_action``.

        Args:
            selector: Id selector of the Trash action button to press.
        """
        try:
            self.query_one(selector, Button).press()
        except (NoMatches, QueryError):
            return

    def action_library_media_trash_restore(self) -> None:
        """Keyboard "r": restore the selected Trash item (task-31635 item 3)."""
        self._press_library_media_trash_action("#library-media-trash-restore")

    def action_library_media_trash_delete(self) -> None:
        """Keyboard "x": arm the permanent-delete confirmation (task-31635)."""
        self._press_library_media_trash_action("#library-media-trash-delete")

    @on(Button.Pressed, "#library-media-trash-delete")
    def handle_library_media_trash_delete(self, event: Button.Pressed) -> None:
        """Open inline confirmation for one captured fresh Trash identity."""
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        self._media_state.trash_focus_identity = "#library-media-trash-delete-cancel"
        self._media_state.trash_focus_authority_generation = getattr(
            self._notes_state, "focus_intent_generation", 0
        )
        target = self._library_media_trash_browse_controller.open_delete_confirmation()
        if target is None:
            self._media_state.trash_focus_identity = "#library-media-trash-delete"

    @on(Button.Pressed, "#library-media-trash-delete-confirm")
    def handle_library_media_trash_delete_confirm(self, event: Button.Pressed) -> None:
        """Synchronously claim the shared interlock before scheduling deletion."""
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        controller = self._library_media_trash_browse_controller
        captured = controller.state.confirmation_target
        if captured is None:
            return
        claim = controller.claim_mutation()
        if claim is None or claim.target != captured:
            return
        self._claim_library_media_mutation(
            self._permanently_delete_library_media_from_trash(claim),
            on_failure=lambda: controller.finish_mutation_failure(
                claim, _TRASH_PERMANENT_DELETE_FAILURE_COPY
            ),
        )

    async def _permanently_delete_library_media_from_trash(
        self, claim: MediaTrashMutationClaim
    ) -> None:
        """Permanently delete one captured Trash item through the sole service seam."""
        target = claim.target
        started_at = self._notes_state.focus_intent_generation
        # Lazy: ADR-097 payload.
        from .library_media_focus_preservation import user_moved_since
        committed = False
        failure_copy: str | None = None
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            permanently_delete = getattr(service, "permanently_delete_media_item", None)
            result: Any = None
            if callable(permanently_delete):
                try:
                    result = await self._run_library_service_call(
                        permanently_delete,
                        mode="local",
                        media_id=target.backing_media_id,
                        isolate_in_worker=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to permanently delete a Library media item from "
                        "Trash (error_type={}).",
                        type(exc).__name__,
                    )
            if not LibraryMediaController._valid_library_media_trash_delete_ack(
                result,
                media_id=target.backing_media_id,
            ):
                failure_copy = _TRASH_PERMANENT_DELETE_FAILURE_COPY
                return

            title = LibraryMediaController._bounded_library_media_trash_title(target.title)
            notice = f"Deleted '{title}' permanently."
            committed = (
                self._library_media_trash_browse_controller.finish_mutation_commit(
                    claim, notice
                )
            )
        finally:
            # task-31275: the permanently deleted row was already out of the
            # normal Media page, but ``_begin_library_media_mutation`` fenced
            # that page AND its facets -- completing normally is what lifts
            # the fence, so returning to Media needs no manual Retry.
            self._complete_library_media_mutation(committed=committed)
            if failure_copy is not None:
                accepted = (
                    self._library_media_trash_browse_controller.finish_mutation_failure(
                        claim, failure_copy
                    )
                )
                if accepted:
                    if not user_moved_since(self, started_at):
                        self._media_state.trash_focus_identity = (
                            "#library-media-trash-delete"
                        )
                        self._media_state.trash_focus_authority_generation = (
                            self._notes_state.focus_intent_generation
                        )
                    self._notify_library_media_delete_warning(failure_copy)
            elif committed:
                self._library_media_trash_browse_controller.request_after_mutation(
                    claim,
                    # None: a control the user chose meanwhile keeps focus.
                    focus_identity=None
                    if user_moved_since(self, started_at)
                    else f"#library-media-trash-row-{target.page_index}",
                )

    @on(Button.Pressed, "#library-media-trash-restore")
    def handle_library_media_trash_restore(self, event: Button.Pressed) -> None:
        """Hand the selected trash item's restore off to a worker (task-4025).

        Reads the RESOLVED selection synchronously (the state builder's
        fallback-to-first-row, exactly what the "▸" marker shows) before
        any recompose could change it, then claims the SHARED
        ``_library_media_bulk_delete_in_flight`` flag and schedules into
        the SAME exclusive ``library_media_bulk_delete`` worker group as
        delete/Undo/single-delete: this is the FOURTH mutator of the
        shared ``_local_source_records["media"]`` / ``_local_source_counts
        ["media"]`` state, so it joins the one interlock (PR-1473's
        one-flag rule) instead of racing it.

        Args:
            event: Button press event emitted by the Trash view's "Restore".
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        controller = self._library_media_trash_browse_controller
        claim = controller.claim_mutation()
        if claim is None:
            return
        self._claim_library_media_mutation(
            self._restore_library_media_from_trash(claim),
            on_failure=lambda: controller.finish_mutation_failure(
                claim, _TRASH_RESTORE_FAILURE_COPY
            ),
        )

    async def _restore_library_media_from_trash(
        self, claim: MediaTrashMutationClaim
    ) -> None:
        """Restore one trashed item via the existing seam (task-4025).

        ``media_reading_scope_service.restore_media_item(mode="local")``
        wraps ``MediaDatabase.restore_from_trash`` -- pressing Restore on
        the Trash surface IS the explicit restore decision task-4026's
        contract requires (an ``is_trash=0`` flag flip on the existing
        row; this path never rewrites the row's ``url``, so task-4026's
        one-directional url-canonicalization edge -- which lives only in
        ``add_media_with_keywords``'s restore-by-re-import -- cannot occur
        here). The response is validated against the captured identity and
        restored state, then only a bounded title/type/state summary is
        retained in ``_local_source_records["media"]``. Content, documents,
        and versions never enter the retained rail snapshot.

        No receipt is left (ADR-055: receipts accompany destruction;
        restore is recovery) -- feedback is the row leaving the Trash
        list, both counts moving, and the transient notice line.

        Args:
            claim: Immutable row identity and lifecycle captured by the controller
                before it fences outstanding reads.
        """
        target = claim.target
        started_at = self._notes_state.focus_intent_generation
        # Lazy: ADR-097 payload.
        from .library_media_focus_preservation import user_moved_since
        committed = False
        restored_items: tuple[Mapping[str, Any], ...] = ()
        failure_copy: str | None = None
        try:
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            restore_media_item = getattr(service, "restore_media_item", None)
            restored_record: Mapping[str, Any] | None = None
            if callable(restore_media_item):
                try:
                    result = await self._run_library_service_call(
                        restore_media_item,
                        mode="local",
                        media_id=target.backing_media_id,
                        include_content=False,
                        include_versions=False,
                        isolate_in_worker=True,
                    )
                    restored_record = (
                        LibraryMediaController._validated_library_media_trash_restore_summary(
                            result,
                            media_id=target.backing_media_id,
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to restore a Library media item from the "
                        "Trash view (error_type={}).",
                        type(exc).__name__,
                    )
            if restored_record is None:
                failure_copy = _TRASH_RESTORE_FAILURE_COPY
                return

            title = LibraryMediaController._bounded_library_media_trash_title(target.title)
            notice = f"Restored '{title}'."
            committed = (
                self._library_media_trash_browse_controller.finish_mutation_commit(
                    claim, notice
                )
            )
            if not committed:
                return

            # task-31275: the same bounded summary the bulk-delete Undo path
            # hands back, so the fenced page reconciles its OWN restore
            # instead of demanding a manual Retry on return to Media.
            restored_items = (
                self._library_media_mutation_summary(
                    f"local:media:{target.backing_media_id}", restored_record
                ),
            )

            existing_ids = {
                self._source_record_id(record)
                for record in self._local_source_records.get("media", ())
            }
            if self._source_record_id(restored_record) not in existing_ids:
                self._local_source_records["media"] = self._local_source_records.get(
                    "media", ()
                ) + (restored_record,)
                self._local_source_counts["media"] = (
                    self._local_source_counts.get("media", 0) + 1
                )

            if self.is_mounted:
                # Full recompose, mirroring ``_undo_library_media_bulk_
                # delete``'s tail: the rail's "Media N" count just changed
                # too, and the canvas-scoped sync deliberately skips the
                # rail.
                self.refresh(recompose=True)
                self.call_after_refresh(self._focus_library_media_trash_entry)
        finally:
            self._complete_library_media_mutation(
                committed=committed,
                upsert_items=restored_items,
            )
            if failure_copy is not None:
                accepted = (
                    self._library_media_trash_browse_controller.finish_mutation_failure(
                        claim, failure_copy
                    )
                )
                if accepted:
                    if not user_moved_since(self, started_at):
                        self._media_state.trash_focus_identity = (
                            "#library-media-trash-restore"
                        )
                        self._media_state.trash_focus_authority_generation = (
                            self._notes_state.focus_intent_generation
                        )
                    self._notify_library_media_delete_warning(failure_copy)
            elif committed:
                self._library_media_trash_browse_controller.request_after_mutation(
                    claim,
                    # None: a control the user chose meanwhile keeps focus.
                    focus_identity=None
                    if user_moved_since(self, started_at)
                    else f"#library-media-trash-row-{target.page_index}",
                )

    # -- TASK-36952.3.5 movers (17), byte-for-byte, original file order --
    def _library_media_analysis_provider_reason(self) -> str:
        """Why the Reader's Generate cannot run, or "" when it can.

        task-28007 AC#5: resolved through the same seam the Generate
        handler and the ingest path use, so the disabled control's reason,
        the post-click refusal, and the import receipt are one sentence
        with one source. Called once per viewer build/sync.

        Returns:
            The user-facing reason, or "" when an analysis call can be made.
        """
        return analysis_unavailable_reason(
            resolve_ingest_analysis_provider(self.app_instance.app_config)
        )

    async def _save_library_media_analysis(
        self,
        media_id: str,
        *,
        content: str,
        analysis_content: str,
        viewer_owned: bool = True,
    ) -> bool:
        """Persist an analysis edit as a new document version, then re-fetch detail.

        Guards against a missing ``save_analysis_version`` service or a
        failed write by logging the failure and surfacing a quiet notice,
        but always re-fetches detail afterwards so the viewer never shows a
        stale/half-applied edit. Analysis (re)generation via an LLM is
        explicitly out of scope -- this only persists caller-supplied text.

        Args:
            media_id: The Library media item id being edited.
            content: The current document content, sent unchanged alongside
                the edited analysis (``save_analysis_version`` requires it).
            analysis_content: The edited analysis text to persist.
            viewer_owned: False when the caller is the task-28007 bulk run
                rather than the Reader. A bulk item must not clear the
                Reader's editing flag, must not raise one toast per item
                (its receipt counts the failure), and must not re-fetch a
                detail nobody is reading.

        Returns:
            True when the analysis actually persisted. The bulk run counts
            a failed save as a failed item -- this used to be swallowed.
        """
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        save_analysis_version = getattr(service, "save_analysis_version", None)
        service_media_id = self._library_media_backing_id(media_id)
        saved = False
        if callable(save_analysis_version):
            try:
                await self._run_library_service_call(
                    save_analysis_version,
                    mode="local",
                    media_id=service_media_id,
                    content=content,
                    analysis_content=analysis_content,
                    isolate_in_worker=True,
                )
                saved = True
            except Exception:
                logger.opt(exception=True).warning(
                    f"Failed to save Library media analysis for {media_id!r}."
                )
                if viewer_owned:
                    self._notify_library_media_analysis_warning(
                        "Could not save analysis changes; showing the latest "
                        "saved version."
                    )
        elif viewer_owned:
            self._notify_library_media_analysis_warning(
                "Analysis editing is unavailable."
            )
        if viewer_owned:
            self._media_state.editing_analysis = False
            # TASK-34000.22: the Reader's form closes on every outcome.
            self._media_state.analysis_draft = None
        if viewer_owned or media_id == self._media_state.selected_media_id:
            # A bulk item nobody is reading needs no detail re-fetch (that
            # call pulls the whole document and then discards it for any id
            # that is not the open selection); the OPEN item still refreshes
            # so the Reader never shows a stale analysis -- and an untouched
            # form open on it follows the new analysis (final review I-1).
            await self._refresh_open_library_media_detail(media_id)
        if viewer_owned:
            # TASK-34000.32 (L-07, AC#2): see the metadata twin (review M2).
            self._return_library_media_form_focus_after_save("analysis", media_id)
        if saved:
            # Qodo on #2475: the list row learns about the analysis the app
            # just made durable, instead of waiting for the next page fetch.
            # One seam covers both producers -- the Reader's Generate/Save
            # and the bulk Analyze run -- because both persist through here.
            # Outside the try above on purpose: this is a READ, and a read
            # that fails must not be reported as a failed save. After the
            # form's focus return (TASK-34000.32 final-review fix round): its
            # row repaint used to run while the Reader rebuild had focus
            # parked, so the canvas's restore landed the first row first.
            await self._reproject_library_media_analysis_row(media_id)
        return saved

    async def _reproject_library_media_analysis_row(self, media_id: str) -> None:
        """Re-read one row's ``has_analysis`` from the projection after a write.

        Qodo on #2475: ``has_analysis`` is a SQL projection frozen into the
        retained row when the page applied, so a freshly saved analysis left
        its own row unmarked until something re-paged the list.

        Asks the projection rather than trusting the write's own claim. Live
        on 2026-09-07 the two disagreed: the Reader's Save returned a version
        record while nothing reached the database (``create_document_version``
        documents that it "assumes it's called within an existing transaction
        context", and this service calls it standalone), so a row patched
        from the write said "analysed" beside a Reader still saying "No
        analysis yet.". One targeted id-scoped SELECT on a human-paced
        gesture cannot say that; it is never on the page path.

        Args:
            media_id: The canonical media id whose row should be re-read.

        Returns:
            None. A missing service, an unresolvable id, or a failed read
            leaves the row exactly as it was -- the next page fetch is still
            authoritative.
        """
        controller = self._library_media_browse_controller
        # task-31961: the membership test goes ABOVE the fetch. A bulk
        # Analyze over a multi-page selection saves items the retained page
        # never mounted, and an id-scoped SELECT for one of those can only
        # be thrown away -- ``note_analysis_state`` would refuse it anyway,
        # one round trip later. (This subsumes the old "no retained items at
        # all" guard: an empty page holds no member.)
        target = str(media_id)
        if not any(str(item["id"]) == target for item in controller.retained_items):
            return
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        search_media = getattr(service, "search_media", None)
        backing_id = library_media_int_backing_id(media_id)
        if not callable(search_media) or backing_id is None:
            return
        try:
            payload = await self._run_library_service_call(
                search_media,
                mode="local",
                query="",
                library_summary=True,
                isolate_in_worker=True,
                id_allowlist=[backing_id],
                limit=1,
                offset=0,
            )
        except Exception:
            # Silent on purpose (and no new diagnostic owner): this is a
            # decoration read. A row that keeps its previous marker for one
            # more page fetch is the understating direction, and the save
            # itself already reported its own outcome.
            return
        items = payload.get("items", []) if isinstance(payload, Mapping) else []
        if not items:
            return
        row = items[0]
        if controller.note_analysis_state(
            str(row.get("id") or ""), has_analysis=bool(row.get("has_analysis"))
        ):
            _sync_library_canvas(self, "media", allow_screen_fallback=False)

    def _notify_library_media_analysis_warning(self, message: str) -> None:
        """Surface a quiet warning notice for a failed analysis-edit save.

        Args:
            message: Human-readable warning text to notify with.
        """
        notify = getattr(self.app_instance, "notify", None)
        if callable(notify):
            notify(message, severity="warning")

    @on(Button.Pressed, "#library-media-analysis-generate")
    def handle_library_media_analysis_generate(self, event: Button.Pressed) -> None:
        """Generate an analysis for the open item via the configured provider.

        task-28006: resolves the provider through the same seam the ingest
        path uses (``resolve_ingest_analysis_provider``), so the promise
        made here and the ingest receipt can never disagree. Not-ready
        surfaces the resolver's own honest reason instead of dispatching;
        ready flips the section into its "Generating analysis…" state and
        hands the call to a worker.

        Args:
            event: Button press event from the Analysis section's Generate
                action.
        """
        event.stop()
        if self._media_state.generating_analysis:
            return
        # TASK-34000.18 fix round 1 (I-3): the content below is the loaded
        # detail's, so the result is saved to the Reader's item.
        media_id = self._library_media_reader_target_id()
        if not media_id:
            return
        resolution = resolve_ingest_analysis_provider(self.app_instance.app_config)
        reason = analysis_unavailable_reason(resolution)
        if reason:
            # Belt and braces behind the disabled control (AC#5): same
            # sentence the button already wears, so a click that somehow
            # lands (a stale mount, a keyboard route) never contradicts it.
            self._notify_library_media_analysis_warning(reason)
            return
        detail = (
            self._media_state.detail
            if isinstance(self._media_state.detail, Mapping)
            else {}
        )
        content = str(detail.get("content") or "")
        if not content.strip():
            self._notify_library_media_analysis_warning(
                "This item has no content to analyze."
            )
            return
        self._media_state.generating_analysis = True
        self._sync_library_media_viewer_or_recompose()
        self.run_worker(
            self._generate_library_media_analysis(
                media_id, content=content, resolution=resolution
            ),
            group="library_media_analysis_generate",
        )

    async def _generate_library_media_analysis(
        self,
        media_id: str,
        *,
        content: str,
        resolution: Any,
        viewer_owned: bool = True,
    ) -> bool:
        """Dispatch the analysis LLM call off-thread, then persist the result.

        Always clears the generating flag and re-fetches detail so the
        viewer never sticks in the progress state. On any failure the flag
        is cleared and a quiet warning is surfaced; nothing is persisted.

        Args:
            media_id: The open Library media item id.
            content: The document content to analyze.
            resolution: The ready ``IngestAnalysisResolution`` describing the
                provider, credential, and sampling parameters.
            viewer_owned: False when the task-28007 bulk run is the caller.
                A bulk item must not clear the Reader's "Generating
                analysis…" state (a concurrent Reader generation owns it),
                must not recompose the Reader, and must not toast per item.

        Returns:
            True when an analysis was produced and handed to the save seam.
            task-28007 AC#4: the bulk run counts failures from this, since
            a provider that returns nothing raises nothing.
        """
        try:
            analysis_text = await asyncio.to_thread(
                self._dispatch_library_media_analysis, content, resolution
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Analysis generation failed for {media_id!r}."
            )
            analysis_text = ""
        analysis_text = (analysis_text or "").strip()
        if viewer_owned:
            self._media_state.generating_analysis = False
        if not analysis_text:
            if viewer_owned:
                self._notify_library_media_analysis_warning(
                    "Analysis generation returned nothing; the item is unchanged."
                )
                self._sync_library_media_viewer_or_recompose()
            return False
        return await self._save_library_media_analysis(
            media_id,
            content=content,
            analysis_content=analysis_text,
            viewer_owned=viewer_owned,
        )

    def _dispatch_library_media_analysis(self, content: str, resolution: Any) -> str:
        """Call the resolved provider once and return the analysis text.

        Runs on a worker thread (``chat_api_call`` is synchronous). The
        credential is already resolved by the provider seam, so
        ``api_key_resolved=True`` bypasses a second lookup.

        Args:
            content: The document content to analyze.
            resolution: The ready ``IngestAnalysisResolution``.

        Returns:
            The extracted analysis text, or ``""`` when the response carried
            none.
        """
        user_prompt = (
            f"Analyze and summarize the following content.\n\n---\n\n{content}"
        )
        response = chat_api_call(
            api_endpoint=resolution.dispatch_name,
            messages_payload=[{"role": "user", "content": user_prompt}],
            api_key=resolution.api_key,
            temp=resolution.temperature,
            system_message=resolution.system_prompt,
            streaming=False,
            minp=resolution.min_p,
            topp=resolution.top_p,
            model=resolution.model,
            max_tokens=resolution.max_tokens,
            api_key_resolved=True,
        )
        return extract_response_content(response)

    @on(Button.Pressed, "#library-media-analyze-selected")
    def handle_library_media_analyze_selected(self, event: Button.Pressed) -> None:
        """Analyze every selected media item in one run (task-28007 AC#4).

        The whole basket, in selection order (ADR-067 amendment 2026-12-11)
        -- not the rendered rows, which hold only this page's part of it.
        The run resolves the basket before its first item (amendment point
        4), so an item trashed elsewhere is named, not counted as failed.

        Args:
            event: The Select-mode "Analyze" bulk-action button press.
        """
        event.stop()
        if self._media_state.bulk_delete_in_flight:
            return
        self._start_library_media_analyze(
            self._media_state.row_selection.ordered_ids,
            overwrite=False,
            resolve_basket=True,
        )

    @on(Button.Pressed, "#library-media-keywords-selected")
    def handle_library_media_keywords_selected(self, event: Button.Pressed) -> None:
        """Open or close the Keywords… chooser (TASK-34000.32, L-19 AC#5).

        Two choices in the Notes select strip's grammar (TASK-34000.29 N-14).
        Nothing is written here. Opening lands focus on the first choice;
        closing returns it to Keywords….

        Args:
            event: The select toolbar's "Keywords…" press.
        """
        event.stop()
        state = self._media_state
        if (
            state.bulk_delete_in_flight
            or not state.select_mode
            or not state.row_selection.count
        ):
            return
        state.keyword_choices_visible = not state.keyword_choices_visible
        _sync_library_canvas(
            self,
            "media",
            then=partial(
                self._focus_library_control,
                "#library-media-keyword-add"
                if state.keyword_choices_visible
                else "#library-media-keywords-selected",
            ),
        )

    @on(Button.Pressed, ".library-media-keyword-choice")
    def handle_library_media_keyword_choice(self, event: Button.Pressed) -> None:
        """Ask for the keyword one Keywords… choice adds or removes (AC#5).

        The chooser closes first and focus goes back to Keywords…, so that is
        the opener the dialog returns focus to. Nothing is written until the
        dialog's Apply; Escape, Cancel or the backdrop write nothing.

        Args:
            event: An "Add keyword…" or "Remove keyword…" press.
        """
        event.stop()
        state = self._media_state
        remove = getattr(event.button, "choice_value", "") == "remove"
        media_ids = state.row_selection.ordered_ids
        state.keyword_choices_visible = False
        runnable = bool(
            media_ids and state.select_mode and not state.bulk_delete_in_flight
        )
        if runnable and self._library_media_editor_dirty():
            self._notify_media_editor_dirty_veto()
            runnable = False

        def focus_opener_then_ask() -> None:
            # Synchronously (``Widget.focus`` is deferred): the dialog records
            # the focused widget as the opener it returns focus to, and the
            # choice that was focused left with the strip (the Notes twin's
            # live finding, TASK-34000.29 N-14).
            for opener in self.query("#library-media-keywords-selected").results(
                Button
            ):
                self.set_focus(opener, scroll_visible=False)
            if runnable:
                self._ask_library_media_bulk_keyword(media_ids, remove=remove)

        _sync_library_canvas(self, "media", then=focus_opener_then_ask)

    def _ask_library_media_bulk_keyword(
        self, media_ids: tuple[str, ...], *, remove: bool
    ) -> None:
        """Push the one-keyword dialog; its title names the off-page count.

        Args:
            media_ids: The basket, in selection order.
            remove: Whether the choice was Remove keyword….
        """
        # Imported here (ADR-097), as the Notes twin does.
        from ...Widgets.Library.library_note_folder_dialog import (
            LibraryNoteKeywordDialog,
        )

        count = len(media_ids)
        noun = "item" if count == 1 else "items"
        basket = set(media_ids)
        on_page = sum(
            str(item.get("id")) in basket
            for item in self._library_media_browse_controller.retained_items
        )
        off_page = count - on_page
        where = f" ({off_page} not on this page)" if off_page > 0 else ""
        title = (
            f"Remove a keyword from {count} {noun}{where}"
            if remove
            else f"Add a keyword to {count} {noun}{where}"
        )
        # The Apply starts the write only after the dialog has handed focus
        # back to Keywords… (review minor 2): claimed inside the dismissal,
        # the dialog's late restore re-focused a Keywords… the write's repaint
        # then pruned, and Textual parked focus on the pane grip (where Enter
        # collapses the pane). Claimed after it, the claim's own parking on
        # nothing holds until the completion lands Keywords….
        self.app.push_screen(
            LibraryNoteKeywordDialog(title=title),
            lambda keyword: (
                self.call_after_refresh(
                    self._bulk_keyword_library_media, media_ids, keyword, remove=remove
                )
                if keyword
                else None
            ),
        )

    def _bulk_keyword_library_media(
        self, media_ids: tuple[str, ...], keyword: str, *, remove: bool
    ) -> bool:
        """Validate one keyword, then claim the Media write interlock for the run.

        The text goes through the metadata form's own field sanitizer
        (``input_validation``), then must name exactly one keyword: a comma
        would smuggle in a second, and a lone comma names none (the Notes
        twin's rule, TASK-34000.29 N-14; its review R0 M-8: never a silent
        close). A refusal is one literal toast and claims nothing.

        Args:
            media_ids: The basket when the dialog opened, in selection order.
            keyword: The dialog's trimmed text.
            remove: Remove the keyword instead of adding it.

        Returns:
            Whether the worker was started.
        """
        parts = [
            cleaned
            for item in str(keyword or "").split(",")
            if (cleaned := self._sanitize_media_field(item, max_length=200).strip())
        ]
        notify = _media_app_notify_fn(self)
        if len(parts) != 1:
            if notify is not None:
                notify(
                    "Enter one keyword at a time — a comma separates keywords."
                    if parts
                    else "No keyword entered — nothing changed.",
                    severity="warning",
                    markup=False,
                )
            return False
        if not media_ids or not getattr(self._media_state, "select_mode", True):
            return False
        if self._media_state.bulk_delete_in_flight:
            if notify is not None:
                notify(LIBRARY_MEDIA_CHANGE_IN_PROGRESS_COPY, severity="warning")
            return False
        self.set_focus(None)
        self._media_state.bulk_keyword_target_ids = frozenset(media_ids)
        if _library_media_edit_fields_locked(self):
            setter = getattr(self, "_set_library_media_edit_fields_disabled", None)
            if callable(setter):
                setter(True)
        self._claim_library_media_mutation(
            self._run_library_media_bulk_keyword(media_ids, parts[0], remove=remove),
            on_failure=partial(_clear_library_media_keyword_edit_lock, self),
        )
        return True

    def _set_library_media_edit_fields_disabled(self, disabled: bool) -> None:
        """Make the mounted metadata form's four fields read-only, or not."""
        for viewer in self.query("#library-media-viewer").results(LibraryMediaViewer):
            viewer.edit_fields_disabled = disabled
        for field in MEDIA_EDIT_FORM_FIELDS:
            for widget in self.query(f"#library-media-edit-{field}").results(Input):
                widget.disabled = disabled

    async def _run_library_media_bulk_keyword(
        self, media_ids: tuple[str, ...], keyword: str, *, remove: bool
    ) -> None:
        """Worker: add or remove ``keyword`` on the basket, then one receipt.

        TASK-34000.32 (L-19, AC#5; ADR-067 amendment 2026-12-11, point 4),
        under the Media write interlock the Apply claimed:

        1. The basket is resolved first, as every bulk action does. What is
           gone is named and leaves the selection; a read that fails writes
           nothing and drops nothing.
        2. Only ids still selected after those reads are written, in
           selection order (Task 6b's N-1 rule); a select mode that ended
           meanwhile retires the run.
        3. Per item, like the bulk delete: a refusal is counted and the run
           goes on. Refused items are named in the receipt and leave the
           selection. A missing service refuses nothing: one warning, and
           the selection stays.
        4. The receipt counts only items the keyword changed, and says how
           many already had it (or lacked it); the service writes nothing
           for those.

        The open item's detail is re-read when the run changed it, so the
        Reader's keywords match. The interlock is released on every path.

        Args:
            media_ids: The basket the dialog was asked for, in selection order.
            keyword: One validated keyword.
            remove: Remove it instead of adding it.
        """
        changed: list[str] = []
        try:
            notify = _media_app_notify_fn(self)
            service = _media_reading_scope_service(self)
            update = getattr(service, "update_media_keywords", None)
            if not callable(update):
                if notify is not None:
                    notify("Keyword changes are unavailable.", severity="warning")
                return
            try:
                resolved, unresolved = await self._resolve_library_media_basket(
                    media_ids
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Resolving the Media selection for Keywords failed."
                )
                if notify is not None:
                    notify(
                        "Couldn't check the selected items; no keywords were changed.",
                        severity="warning",
                    )
                return
            if not self._media_state.select_mode:
                return
            await self._drop_unresolved_library_media_selection(
                unresolved, action="Keywords"
            )
            if not self._media_state.select_mode:
                return
            live = self._media_state.row_selection.ids
            failed: list[str] = []
            # Review minor 1: an item that already had the keyword (or lacked
            # it, for Remove) is not rewritten and is not counted as changed.
            unchanged: list[str] = []
            for media_id in (c for c in resolved if c in live):
                try:
                    result = await self._run_library_service_call(
                        update,
                        mode="local",
                        media_id=self._required_library_media_backing_id(media_id),
                        keywords=[keyword],
                        update_mode="remove" if remove else "add",
                        isolate_in_worker=True,
                    )
                except Exception:
                    logger.opt(exception=True).warning(
                        "Bulk keyword change failed for one Library media item."
                    )
                    failed.append(media_id)
                else:
                    unchanged_here = isinstance(result, Mapping) and bool(
                        result.get("unchanged")
                    )
                    (unchanged if unchanged_here else changed).append(media_id)
            if not (changed or unchanged or failed):
                return
            titles = await self._library_media_item_titles(failed) if failed else ()
            self._media_state.row_selection.discard_all(failed)

            def items(n: int) -> str:
                return "item" if n == 1 else "items"

            message = (
                f'Removed "{keyword}" from {len(changed)} {items(len(changed))}'
                if remove
                else f'Added "{keyword}" to {len(changed)} {items(len(changed))}'
            )
            if unchanged:
                message += (
                    f"; {len(unchanged)} did not have it"
                    if remove
                    else f"; {len(unchanged)} already had it"
                )
            message += "."
            if failed:
                message += (
                    f" Couldn't change {len(failed)} {items(len(failed))} "
                    f"({library_media_report_names(len(failed), titles)}); "
                    + ("it left" if len(failed) == 1 else "they left")
                    + " the selection."
                )
            if callable(notify):
                # Literal: the keyword and the titles are user text.
                notify(
                    message,
                    severity="warning" if failed else "information",
                    markup=False,
                )
            loaded_id = self._media_state.reader_session.loaded_id
            if (
                loaded_id
                and loaded_id in changed
                and isinstance(self._media_state.detail, Mapping)
            ):
                await self._refresh_open_library_media_detail(loaded_id)
        finally:
            _clear_library_media_keyword_edit_lock(self)
            # The completion refresh recomposes the canvas and would strand
            # focus on the pane grip; it lands back on Keywords… while the
            # basket still holds items (the bulk delete's Undo precedent) --
            # but only while focus is still parked where the claim put it
            # (final review M-4, Task 1's I1 rule): a control the user moved
            # to during the write keeps it.
            focused = self.focused
            parked = (
                focused is None
                or not focused.is_attached
                or focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
            )
            self._complete_library_media_mutation(
                committed=bool(changed),
                focus_identity=(
                    "#library-media-keywords-selected"
                    if parked
                    and self._media_state.select_mode
                    and self._media_state.row_selection.count
                    else ""
                ),
            )

    async def _refresh_open_library_media_detail(self, media_id: str) -> None:
        """Re-read the Reader's item after a bulk write, carrying its forms along.

        Final review I-1 (TASK-34000.32): an authoring form's draft is seeded
        from the saved values when it opens and is not a compose input, so a
        bulk write (Keywords…, Analyze) under an open, untouched form left it
        holding the old values -- dirty though nobody typed, and its Save
        wrote them back over the bulk change. After the re-read, every field
        the user has not touched follows the new saved values, in the draft
        and in the mounted field; a typed field keeps the typed text.

        A field is untouched only while its draft AND its mounted widget both
        still hold the old saved value (final re-review N-1: a keystroke whose
        ``Changed`` has not reached the draft yet is never overwritten). A
        failed re-read carries nothing -- its baseline is empty, and carrying
        it blanked the form for a Save to write (final re-review NI-1); a
        wholly untouched form is closed instead, since Retry would repaint it
        stale and dirty, and a form holding typed text is left as it is.

        Args:
            media_id: The Reader's item a bulk write just changed.
        """
        edit_before, analysis_before = self._library_media_editor_baseline()
        await self._refresh_library_media_detail(media_id)
        state = self._media_state
        if state.reader_session.loaded_id != media_id:
            return
        reread = isinstance(state.detail, Mapping)
        edit_after, analysis_after = self._library_media_editor_baseline()
        changed = False
        draft = state.edit_draft
        if state.editing and draft is not None:
            fields = {
                field: list(self.query(f"#library-media-edit-{field}").results(Input))
                for field in draft
            }
            untouched = {
                field
                for field, value in draft.items()
                if value == edit_before.get(field)
                and all(widget.value == value for widget in fields[field])
            }
            if not reread:
                if untouched == set(draft):
                    state.editing = False
                    state.edit_draft = None
                    changed = True
            else:
                rebased = {
                    field: edit_after.get(field, "") if field in untouched else value
                    for field, value in draft.items()
                }
                if rebased != draft:
                    state.edit_draft = rebased
                    changed = True
                    for field, value in rebased.items():
                        if value != draft.get(field):
                            for widget in fields[field]:
                                widget.value = value
        areas = list(self.query("#library-media-analysis-edit-text").results(TextArea))
        if (
            state.editing_analysis
            and state.analysis_draft == analysis_before
            and all(area.text == analysis_before for area in areas)
        ):
            if not reread:
                state.editing_analysis = False
                state.analysis_draft = None
                changed = True
            elif analysis_after != analysis_before:
                state.analysis_draft = analysis_after
                changed = True
                for area in areas:
                    area.text = analysis_after
        if changed:
            # Relabels "Discard changes" back to "Cancel" and the footer chip,
            # or closes a form the failed re-read dropped.
            self._sync_library_media_viewer_or_recompose()

    @on(Button.Pressed, "#library-media-analyze-skip")
    def handle_library_media_analyze_skip(self, event: Button.Pressed) -> None:
        """Run the armed choice over the un-analyzed items only (AC#3).

        Args:
            event: The receipt row's "Skip them" press.
        """
        event.stop()
        choice = self._media_state.analyze_choice
        if choice is None:
            return
        if not choice[1]:
            # Every selected item already had one: skipping them all
            # leaves nothing to run, so retire the choice rather than
            # leaving a dead row armed.
            self._clear_library_media_analyze_receipt()
            _sync_library_canvas(self, "media")
            return
        # Already partitioned, and these ids have no analysis by
        # construction -- ``overwrite=True`` skips a second read pass, it
        # does not overwrite anything.
        self._start_library_media_analyze(choice[1], overwrite=True)

    @on(Button.Pressed, "#library-media-analyze-overwrite")
    def handle_library_media_analyze_overwrite(self, event: Button.Pressed) -> None:
        """Run the armed choice over every selected item (AC#3's explicit yes).

        Args:
            event: The receipt row's "Overwrite" press.
        """
        event.stop()
        choice = self._media_state.analyze_choice
        if choice is None:
            return
        self._start_library_media_analyze(choice[0], overwrite=True)

    @on(Button.Pressed, "#library-media-analyze-retry")
    def handle_library_media_analyze_retry(self, event: Button.Pressed) -> None:
        """Re-run only the items the last run failed on (AC#4).

        Args:
            event: The receipt row's "Retry failed" press.
        """
        event.stop()
        failed = self._media_state.analyze_failed_ids
        if not failed:
            return
        self._start_library_media_analyze(failed, overwrite=True)

    @on(Button.Pressed, "#library-media-analyze-receipt-dismiss")
    def handle_library_media_analyze_receipt_dismiss(
        self, event: Button.Pressed
    ) -> None:
        """Clear the bulk-Analyze receipt (or its armed choice).

        Args:
            event: The receipt row's "Dismiss" press.
        """
        event.stop()
        self._clear_library_media_analyze_receipt()
        _sync_library_canvas(self, "media")

    def _clear_library_media_analyze_receipt(self) -> None:
        """Return every bulk-Analyze receipt field to its default."""
        self._media_state.analyze_total = 0
        self._media_state.analyze_done = 0
        self._media_state.analyze_failed_ids = ()
        self._media_state.analyze_choice = None

    def _start_library_media_analyze(
        self,
        media_ids: tuple[str, ...],
        *,
        overwrite: bool,
        on_item_done: Callable[[str, bool, str], None] | None = None,
        resolve_basket: bool = False,
    ) -> None:
        """Refuse, or claim the run and hand it to the one worker group.

        Shared by the bulk gesture and the receipt's own Skip/Overwrite/
        Retry actions, so all four obey the same one-run-at-a-time rule and
        the same provider gate. Also the entry point for a run over an
        ARBITRARY id set (task-28007 AC#1: an import run's analysis-skipped
        rows) -- there is no second loop; every caller shares this one.

        Args:
            media_ids: Ids to analyze, in the caller's order (the bulk
                gesture passes selection order, TASK-34000.32).
            overwrite: Whether items that already carry an analysis are
                included. True SKIPS the AC#3 partition entirely, so a
                caller passing True owns that gate: only pass it for an id
                set the user has already chosen (Overwrite), or one already
                known to carry no analysis (Skip them, Retry failed).
            on_item_done: Optional per-item hook, ``(media_id, ok, reason)``,
                called after each item's outcome is counted in the loop
                below. Lets a caller outside the Media canvas (the Import
                queue) learn per-item outcomes without a second loop of its
                own. NOT called for an id the AC#3 partition pass diverts
                into the armed Skip/Overwrite choice -- that id ran through
                neither branch, so there is no outcome to report yet. Its
                presence also selects which surface ``on_unmount``'s
                interrupted-run notice points back at (``self.
                _library_media_analyze_origin``, fix round 1 I-3).
            resolve_basket: Whether the run first resolves ``media_ids``
                against the Library (TASK-34000.32, ADR-067 amendment point
                4). Only the Select-mode gesture asks: its ids are a basket
                that may hold items trashed or deleted elsewhere. Leaving
                select mode then waits for that read to succeed.
        """
        if self._media_state.analyze_running:
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify("Analysis already running", severity="warning")
            return
        if not media_ids:
            return
        # Belt and braces behind the disabled bulk action, and a fresh read
        # rather than the select-mode memo: a provider configured since
        # entry must not be refused (mirrors the Reader's Generate guard).
        resolution = resolve_ingest_analysis_provider(self.app_instance.app_config)
        reason = analysis_unavailable_reason(resolution)
        if reason:
            self._notify_library_media_analysis_warning(reason)
            return
        self._media_state.analyze_reason_cache = None
        self._clear_library_media_analyze_receipt()
        if self._media_state.select_mode and not resolve_basket:
            # task-31233's precedent, including its canvas sync: a bulk
            # action that runs leaves select mode, and without the repaint
            # the checkbox toolbar stays on screen over an already-cleared
            # selection until the worker's first sync -- a whole partition
            # pass (one DB read per selected id) later. A caller outside
            # select mode (the Import queue's run) never enters it, so this
            # block is a no-op there -- verified by test, not special-cased.
            # A basket run leaves only once its read succeeds (the worker).
            self._exit_library_media_select_mode(announce_discard=False)
            _sync_library_canvas(self, "media")
        self._media_state.analyze_running = True
        # (fix round 1, I-3) The unmount notice needs to know where to send
        # the user back to -- derived from ``on_item_done``'s presence, the
        # same signal C-1's branch above already uses to distinguish the
        # two origins.
        self._media_state.analyze_origin = (
            _ANALYZE_ORIGIN_IMPORT
            if on_item_done is not None
            else _ANALYZE_ORIGIN_MEDIA
        )
        self.run_worker(
            self._analyze_library_media_selection(
                media_ids,
                resolution=resolution,
                overwrite=overwrite,
                on_item_done=on_item_done,
                resolve_basket=resolve_basket,
            ),
            group=_ANALYZE_SELECTED_WORKER_GROUP,
            exclusive=True,
            exit_on_error=False,
        )

    async def _analyze_library_media_selection(
        self,
        media_ids: tuple[str, ...],
        *,
        resolution: Any,
        overwrite: bool,
        on_item_done: Callable[[str, bool, str], None] | None = None,
        resolve_basket: bool = False,
    ) -> None:
        """Analyze each id in turn, updating the receipt after every item.

        One worker for the whole run (AC#4). A per-item failure -- a raise
        OR a provider that returned nothing -- is counted and the run
        continues; nothing aborts it. When ``overwrite`` is False and any
        selected item already carries an analysis: a Select-mode caller
        (``on_item_done is None``) gets NOTHING run -- the Skip/Overwrite
        choice is armed in the receipt instead (AC#3). An Import-run caller
        (``on_item_done`` given) has no such card to show, so it auto-skips
        the already-analyzed ids instead and says so (fix round 1, C-1) --
        see the docstring on the branch below.

        Args:
            media_ids: Ids to analyze, in browse order.
            resolution: The ready resolution the gesture already checked.
            overwrite: Whether analyzed items are included.
            on_item_done: See ``_start_library_media_analyze``. Its mere
                presence also selects the C-1 auto-skip behavior above.
            resolve_basket: See ``_start_library_media_analyze``. What is
                gone is named and dropped with the shared sentence and never
                enters the receipt, whose "Retry failed" could not fix it; a
                read that fails analyzes nothing and keeps the basket.
        """
        try:
            if resolve_basket:
                try:
                    media_ids, unresolved = await self._resolve_library_media_basket(
                        media_ids
                    )
                except Exception:
                    logger.opt(exception=True).warning(
                        "Resolving the Media selection for Analyze failed."
                    )
                    if (notify := _media_app_notify_fn(self)) is not None:
                        notify(
                            "Couldn't check the selected items; nothing was analyzed.",
                            severity="warning",
                        )
                    return
                if not self._media_state.select_mode:
                    return
                await self._drop_unresolved_library_media_selection(
                    unresolved, action="Analyze"
                )
                # Re-review N-1: the toolbar stayed live through those reads.
                # A Done retires the press, as it does Delete's arm (a new
                # session started since is left alone); a deselect is
                # honoured -- only ids still selected run, in selection order.
                if not self._media_state.select_mode:
                    return
                live = self._media_state.row_selection.ids
                media_ids = tuple(c for c in media_ids if c in live)
                if not media_ids:
                    return
                # Fix round 1 (review I-1): the basket is consumed only now,
                # with the read done and a run to start -- a failed read
                # above keeps it, and select mode, as the user built them.
                # The repaint is task-31233's, one read after the press.
                if self._media_state.select_mode:
                    self._exit_library_media_select_mode(announce_discard=False)
                    _sync_library_canvas(self, "media")
            if not overwrite:
                unanalyzed = await self._library_media_unanalyzed_ids(media_ids)
                if len(unanalyzed) != len(media_ids):
                    if on_item_done is None:
                        self._media_state.analyze_choice = (media_ids, unanalyzed)
                        return
                    # (fix round 1, C-1) The Import queue has no
                    # Skip/Overwrite card to arm -- doing so here left an
                    # Import-started run with NOTHING visible: no
                    # receipts, no notice, the button just re-enabled with
                    # its count unchanged. Auto-skip the already-analyzed
                    # ids and say so instead; if that leaves nothing to
                    # run, say THAT and stop -- still no silent no-op.
                    # (Qodo review round, PR #2400 #3) An id dropped here
                    # never entered the loop below, so without an outcome
                    # of its own it stayed counted by "Analyze N skipped"
                    # forever -- every later press just re-discovered it
                    # already analyzed and reported nothing left to run.
                    # Record it as resolved through the SAME hook so it
                    # drops out of the count exactly like a generated one.
                    still_skipped = set(unanalyzed)
                    if on_item_done is not None:
                        for media_id in media_ids:
                            if media_id not in still_skipped:
                                on_item_done(media_id, True, _ANALYZE_AUTO_SKIP_REASON)
                    notify = getattr(self.app_instance, "notify", None)
                    if not unanalyzed:
                        if callable(notify):
                            notify("Nothing left to analyze")
                        return
                    if callable(notify):
                        already_analyzed = len(media_ids) - len(unanalyzed)
                        notify(f"{already_analyzed} already analyzed · skipped")
                media_ids = unanalyzed
            self._media_state.analyze_total = len(media_ids)
            _sync_library_canvas(self, "media", allow_screen_fallback=False)
            for media_id in media_ids:
                exc_reason = ""
                try:
                    persisted = await self._analyze_one_library_media_item(
                        media_id, resolution=resolution
                    )
                except Exception as exc:
                    persisted = False
                    # (fix round 1, I-1) A raised exception carries a real,
                    # specific reason -- capture it rather than falling
                    # through to the generic catch-all, so the receipt says
                    # something an import row's own "analysis failed:
                    # <reason>" line would.
                    exc_reason = str(exc)
                if persisted:
                    self._media_state.analyze_done += 1
                else:
                    self._media_state.analyze_failed_ids += (media_id,)
                if on_item_done is not None:
                    on_item_done(
                        media_id,
                        persisted,
                        (
                            ""
                            if persisted
                            else (exc_reason or _ANALYZE_ITEM_FAILED_REASON)
                        ),
                    )
                # Progress only: if the user has left the media canvas
                # mid-run, a missing canvas must NOT escalate to a
                # whole-screen recompose once per item on whatever screen
                # they moved to. The settling sync below uses the SAME
                # no-fallback rule (task-28007 Task 3, N2 -- this comment
                # used to claim it "keeps the default", which the fix-round-1
                # change to that sync's own ``allow_screen_fallback=False``
                # contradicted).
                _sync_library_canvas(self, "media", allow_screen_fallback=False)
        finally:
            self._media_state.analyze_running = False
            # Same no-fallback rule as the progress syncs: this also runs
            # on the cancellation path, i.e. while the screen is being
            # unmounted, where a whole-screen recompose is both useless and
            # unsafe. A canvas composed later reads these fields anyway.
            _sync_library_canvas(self, "media", allow_screen_fallback=False)
            if on_item_done is not None:
                # task-28007 AC#1/AC#2: an Import-run caller's LAST
                # ``on_item_done`` fires from inside the loop above, before
                # this ``finally`` clears the in-flight flag -- without
                # this, the Import queue's own action would repaint as
                # still-running one frame too early and stay disabled until
                # some unrelated later tick. Guarded on ``on_item_done`` so
                # the Media-canvas-only callers (Select mode) never pay for
                # an Import-canvas sync that is a no-op for them anyway
                # (``_update_library_ingest_dynamic_regions`` itself skips
                # work off the Import canvas). ``allow_screen_fallback=False``
                # (fix round 1, I-2): this also runs on the cancellation
                # path, same as the ``_sync_library_canvas`` call two lines
                # up -- without it, an unmount landing here (canvas already
                # torn down, ``_library_selected_row_id`` still pointing at
                # Import) falls into a whole-screen recompose on a dying
                # screen.
                self._update_library_ingest_dynamic_regions(allow_screen_fallback=False)

    async def _analyze_one_library_media_item(
        self, media_id: str, *, resolution: Any
    ) -> bool:
        """Load one item's content off the loop, then generate its analysis.

        Args:
            media_id: The canonical media id to analyze.
            resolution: The ready resolution shared by the whole run.

        Returns:
            True when an analysis was produced and persisted.
        """
        detail = await self._fetch_library_media_analysis_detail(
            media_id, include_content=True
        )
        content = str(detail.get("content") or "") if detail is not None else ""
        if not content.strip():
            return False
        return await self._generate_library_media_analysis(
            media_id, content=content, resolution=resolution, viewer_owned=False
        )

    async def _library_media_unanalyzed_ids(
        self, media_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        """The subset with no analysis on their newest version (AC#3).

        Read WITHOUT content: only the newest ``DocumentVersions`` row's
        analysis text decides this (``detail_analysis_text``, the same rule
        the Reader's Analysis tab uses), and pulling every document's body
        just to answer it would be the expensive way to ask. An unreadable
        item counts as un-analyzed: the run attempts it and reports its
        own failure rather than silently skipping it.

        Args:
            media_ids: The ids the gesture snapshotted.

        Returns:
            Those ids, in the same order, minus the already-analyzed ones.
        """
        unanalyzed: list[str] = []
        for media_id in media_ids:
            try:
                detail = await self._fetch_library_media_analysis_detail(
                    media_id, include_content=False
                )
            except Exception:
                detail = None
            if detail is None or not detail_analysis_text(detail):
                unanalyzed.append(media_id)
        return tuple(unanalyzed)

    # -- TASK-36952.3.6 movers (16), byte-for-byte, original file order --
    @on(LibraryMediaViewer.SpeakerRenamed)
    def _handle_library_media_speaker_renamed(
        self, event: LibraryMediaViewer.SpeakerRenamed
    ) -> None:
        """Re-read the renamed item so the memoized detail stops being stale.

        TASK-31745: the reader repaints itself the moment the rename lands,
        but this screen's viewer state is memoized by detail IDENTITY -- the
        next sync would otherwise repaint the pre-rename transcript over the
        new name (and re-derive the legend labels from it). Storing a NEW
        detail dict carrying the rewritten content is what clears that memo;
        a full ``_refresh_library_media_detail`` would re-run the reader
        session's request/supersede machinery to change the one field the
        rename touched.

        Touches no widget, so it needs no ``is_mounted`` guard -- the DB read
        is the only thing that can fail here, and a torn-down screen just
        drops the assignment.
        """
        event.stop()
        if event.media_id != self._library_media_selected_backing_id():
            # The selection moved on mid-rename; the next detail load reads
            # the renamed text from the DB anyway.
            return
        detail = self._media_state.detail
        db = getattr(self.app_instance, "media_db", None)
        if not isinstance(detail, Mapping) or db is None:
            return
        if event.content is not None:
            # TASK-34933: the renamed content rides the message -- no
            # full-content re-read on the rename path.
            self._media_state.detail = {**detail, "content": event.content}
            return
        try:
            row = db.get_media_by_id(event.media_id)
        except Exception:  # noqa: BLE001 - a closed/failed DB just means no patch
            return
        if row is not None:
            self._media_state.detail = {**detail, "content": row["content"] or ""}

    def _decorate_library_media_reviewed(
        self, items: Sequence[Mapping[str, Any]]
    ) -> tuple[Mapping[str, Any], ...]:
        """Stamp each browse row's ``reviewed`` from the ACTIVE review set.

        The Media projection cannot know this -- a review set lives in the
        Library collections DB, not the Media DB -- so the exact browse row
        arrives with ``reviewed=None`` and is decorated here, at the one seam
        every Media canvas build routes through (task-28009). A row in the
        set carries its done mark (``True``/``False``); a row outside it, or
        every row when no set is active, keeps ``None``.

        Args:
            items: The controller's retained exact browse rows.

        Returns:
            The rows with ``reviewed`` decorated.

        Note:
            Fails OPEN on a storage error (task-30042 doctrine): an
            unreadable collections DB costs the markers, never the list.
        """
        service = self._review_set_service()
        if service is None:
            return tuple(items)
        # task-31956: ``get_active_review_set`` loads the set HEADER AND
        # every pinned item row (``REVIEW_SET_CAP`` = 500 of them), and this
        # runs at every one of the ~30 viewer-flip sync sites -- a whole-set
        # load to stamp at most a page. The map is memoised against the
        # service's write ``revision``, which every mutating method bumps
        # through its one transaction helper, so a done mark, a set
        # create/activate/deactivate and a dismiss all invalidate it
        # without a per-gesture invalidation call a new writer could forget.
        # Read BEFORE the load, and stamp with THAT (fix round 1): a write
        # committing during the load (``dismiss``/``undismiss`` run through
        # ``asyncio.to_thread`` while this thread decorates) would otherwise
        # be stamped as already included, leaving a stale map under a
        # current revision that no later sync repairs. A stale-LOW stamp
        # only costs one extra read.
        try:
            revision = service.revision
            cached = getattr(self, "_review_done_map_cache", None)
            if cached is not None and cached[0] == revision:
                done_by_id = cached[1]
            else:
                review_set = service.get_active_review_set()
                done_by_id = (
                    None
                    if review_set is None
                    else {item.backing_media_id: item.done for item in review_set.items}
                )
                self._review_done_map_cache = (revision, done_by_id)
        except Exception:
            # Every ASK of the service is inside the guard, stamp included:
            # the failure is deliberately NOT cached, so one transient read
            # error costs one build's markers, not the session's.
            return tuple(items)
        if done_by_id is None:
            return tuple(items)
        return tuple(
            {**item, "reviewed": done_by_id.get(item["backing_media_id"])}
            for item in items
        )

    def _library_media_can_rename_speakers(
        self, db: Any, backing_id: int | None
    ) -> bool:
        """Whether the selected item is a renameable meeting, memoized per id.

        The presentation this feeds is rebuilt on EVERY media selection,
        filter and page change, and the answer costs a DB read plus a
        filesystem `exists()` on the UI thread (fix I3) -- while it can only
        change when the selection does. One slot is enough: the cache is
        keyed by the selected id, so a new selection replaces it.

        Args:
            db: The media database, or None when the app has none.
            backing_id: The selected item's media id, or None.

        Returns:
            True only for a selected meeting recording whose folder survives.
        """
        if backing_id is None or db is None:
            return False
        cached = self._library_media_rename_cache
        if cached is not None and cached[0] == backing_id:
            return cached[1]
        can_rename = can_rename_meeting_speakers(db, backing_id)
        self._library_media_rename_cache = (backing_id, can_rename)
        return can_rename

    def _library_media_selected_backing_id(self) -> int | None:
        """Resolve the Reader's target identity to its positive int id.

        TASK-34000.18 fix round 1 (I-3): every caller is Reader-scoped -- the
        Reader's speaker-rename id, the rename result's identity check and
        the Reader's legend rows (the LIST canvas's own presentation,
        ``_library_media_canvas_presentation``, resolves the list selection
        itself; its preview is off, so that value is inert) -- and a rename
        persisted against the LIST selection wrote the Reader's transcript
        onto another record whenever the two diverged (a pending row
        click, an off-page open). So this reads
        ``_library_media_reader_target_id()``: the loaded item whenever one
        is loaded (final review C-1: whatever the view), the selection
        otherwise. The canonical
        ``"local:media:<id>"`` is resolved by ``_library_media_backing_id``
        (already used by every real mutation path in this screen); this
        just narrows its ``int | str`` result to "a usable id, or None".
        """
        media_id = self._library_media_reader_target_id()
        if not media_id:
            return None
        backing_id = self._library_media_backing_id(media_id)
        return backing_id if type(backing_id) is int and backing_id > 0 else None

    async def _refresh_library_media_detail(
        self,
        media_id: str,
        *,
        entry_origin: bool = False,
        request_generation: int | None = None,
        requested_id: str | None = None,
    ) -> LibraryEntryReconcileResult | None:
        """Fetch and store the full detail for a selected Library media item.

        Mirrors ``_refresh_library_collections_snapshot``: guards against an
        unavailable media service, offloads the (possibly blocking) service
        call via ``_run_library_service_call``, and recomposes once the
        fetched detail (or a cleared/failed state) has been stored.

        Also fetches the item's reading highlights (see
        ``_fetch_library_media_highlights``) so both the detail and the
        highlights section are ready by the single recompose at the end,
        rather than the highlights section popping in on a second refresh.

        Triggered by ``handle_library_media_row`` on media-row selection;
        ``compose_content`` renders the stored ``_library_media_detail`` via
        ``build_library_media_viewer_state`` once this worker completes.

        Args:
            media_id: The Library media item id to fetch full detail for.
        """
        entry_route_key = self._library_entry_route_key() if entry_origin else None
        entry_generation = (
            self._library_snapshot_state_generation if entry_origin else None
        )
        pending = self._media_state.reader_session.pending_request
        reader_identity = self._library_media_reader_identity(media_id)
        requested_id = requested_id or (
            reader_identity[0] if reader_identity is not None else media_id
        )
        external_detail = self._media_state.reader_session.external_detail
        if (
            request_generation is None
            and pending is None
            and reader_identity is not None
            and requested_id == self._media_state.selected_media_id
            and self._media_state.view == "viewer"
        ):
            canonical_id, backing_id = reader_identity
            self._media_state.reader_session = begin_selection(
                self._media_state.reader_session,
                canonical_id,
                backing_id,
                self._media_state.reader_session.selected_title or canonical_id,
                immediate=True,
            )
            pending = self._media_state.reader_session.pending_request
        if request_generation is None:
            request_generation = (
                pending.generation
                if pending is not None and pending.requested_id == requested_id
                else (
                    self._media_state.reader_session.request_generation
                    if external_detail
                    else None
                )
            )
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        get_media_item = getattr(service, "get_media_item", None)
        if not callable(get_media_item):
            if request_generation is not None:
                self._media_state.reader_session = settle_failure(
                    self._media_state.reader_session,
                    request_generation,
                    requested_id,
                    "Media service is unavailable.",
                )
            if self.is_mounted:
                if entry_origin:
                    if entry_route_key != self._library_entry_route_key():
                        return LibraryEntryReconcileResult.SUPERSEDED
                    self.refresh(recompose=True)
                    return LibraryEntryReconcileResult.APPLIED
                # task-21116: targeted media-surface projection (list view).
                await self._apply_library_media_active_surface()
            return None
        resolved_service_media_id = self._library_media_backing_id(media_id)
        if (
            external_detail
            and isinstance(resolved_service_media_id, str)
            and resolved_service_media_id.isdecimal()
        ):
            # Server ingest persists its returned id as text, while the server
            # media client requires the numeric path parameter it reported.
            resolved_service_media_id = int(resolved_service_media_id)
        try:
            detail = await self._run_library_service_call(
                get_media_item,
                # A media item opened from a finished SERVER ingest lives in the
                # server's library, so resolving it locally would find nothing
                # (task-700). Every other route into this viewer is local.
                mode="server" if external_detail else "local",
                media_id=resolved_service_media_id,
                include_content=True,
                include_versions=True,
                isolate_in_worker=True,
            )
        except Exception:
            logger.opt(exception=True).warning(
                f"Failed to load Library media detail for {media_id!r}."
            )
            detail = None
        # Discard out-of-order results: if the user has since selected a
        # different media row (or left the viewer), a slower in-flight fetch
        # for the previous selection must not overwrite the current one. The
        # highlights fetch is a second await point, so re-check after it too
        # and store detail + highlights together only when still current.
        current_session = self._media_state.reader_session
        current_pending = current_session.pending_request
        request_is_current = (
            current_session.external_detail
            and current_session.request_generation == request_generation
            and current_session.loaded_id == requested_id
            if external_detail
            else (
                request_generation is not None
                and current_pending is not None
                and current_pending.generation == request_generation
                and current_pending.requested_id == requested_id
            )
        )
        if not request_is_current or (
            entry_route_key is not None
            and entry_route_key != self._library_entry_route_key()
        ):
            return LibraryEntryReconcileResult.SUPERSEDED if entry_origin else None
        if isinstance(detail, Mapping) and not external_detail:
            # TASK-34000.32 (L-22): the reveal fact, off the event loop.
            detail = await self._annotate_library_media_original_file(detail)
        highlights = (
            []
            if external_detail
            else await self._fetch_library_media_highlights(media_id)
        )
        reading_progress = (
            None
            if external_detail
            else await self._fetch_library_media_reading_progress(media_id)
        )
        current_session = self._media_state.reader_session
        current_pending = current_session.pending_request
        request_is_current = (
            current_session.external_detail
            and current_session.request_generation == request_generation
            and current_session.loaded_id == requested_id
            if external_detail
            else (
                request_generation is not None
                and current_pending is not None
                and current_pending.generation == request_generation
                and current_pending.requested_id == requested_id
            )
        )
        if not request_is_current or (
            entry_route_key is not None
            and entry_route_key != self._library_entry_route_key()
        ):
            return LibraryEntryReconcileResult.SUPERSEDED if entry_origin else None
        if isinstance(detail, Mapping):
            self._media_state.detail = detail
            self._media_state.highlights = highlights
            if request_generation is not None and not external_detail:
                self._cache_library_media_reading_progress(
                    request_generation, requested_id, reading_progress
                )
                self._media_state.reader_session = settle_success(
                    self._media_state.reader_session,
                    request_generation,
                    requested_id,
                )
                self._schedule_library_media_image_preview(
                    request_generation=request_generation,
                    canonical_id=requested_id,
                    backing_id=resolved_service_media_id,
                    detail=detail,
                )
        elif request_generation is not None and not external_detail:
            # Preserve the long-standing open-on-deleted contract after the
            # permanent Reader conversion: a stale Search/RAG result or a
            # record deleted between selection and fetch must not leave the
            # Reader showing an older item's detail under the missing id.
            self._media_state.detail = None
            self._media_state.highlights = []
            self._media_state.reader_session = settle_failure(
                self._media_state.reader_session,
                request_generation,
                requested_id,
                "Media item is unavailable.",
            )
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify("Media item is unavailable.", severity="warning")
        # LIB-13: default the content view per item, from the just-fetched
        # detail's own is_markdown -- computed here (once, at load) rather
        # than on every recompose, so a later Rendered<->Raw toggle press
        # is never silently reset back to the default by an unrelated
        # recompose (mirrors the note editor's ``_notes_state.preview``
        # not being re-derived on every render).
        self._media_state.content_mode = (
            "rendered"
            if isinstance(self._media_state.detail, Mapping)
            and self._library_media_viewer_state_cached(
                self._media_state.detail
            ).is_markdown
            else "raw"
        )
        # task-31271 seam (d): several Reader chips are gated on the SETTLED
        # session -- l/c/t are off while a detail request is in flight (the
        # actions would combine a new id with stale detail), so the footer
        # registered at open time advertised none of them and nothing
        # re-derived it once the fetch landed. Live: the three chips only
        # appeared after an unrelated F6.
        self._register_footer_shortcuts()
        if (
            entry_generation is not None
            and entry_generation != self._library_snapshot_state_generation
        ):
            # The worker still owns and settles its fetched state, but a
            # newer same-route snapshot owns projection into the permanent
            # Reader (the pre-shell replacement seam enforced this fence).
            current_route_key = self._library_entry_route_key()
            if entry_route_key == current_route_key and self.is_attached:
                self._library_entry_reconcile_dirty = True
                self._schedule_library_entry_reconcile(
                    self._library_snapshot_state_generation,
                    current_route_key,
                )
            return LibraryEntryReconcileResult.SUPERSEDED
        if self.is_mounted:
            if entry_origin:
                if entry_route_key != self._library_entry_route_key():
                    return LibraryEntryReconcileResult.SUPERSEDED
                await self._apply_library_media_active_surface()
                return LibraryEntryReconcileResult.APPLIED
            # task-15458: deliberately defer the legacy non-entry refresh.
            # The open-time compose may already be rendering this exact detail;
            # the identity guard below avoids a duplicate large-document parse.
            self.call_next(self._recompose_library_media_detail_if_unrendered)
        return None

    async def _fetch_library_media_reading_progress(
        self, media_id: str
    ) -> Mapping[str, Any] | None:
        """Fetch local progress for a detail request that still owns Reader."""
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        get_progress = getattr(service, "get_reading_progress", None)
        if not callable(get_progress):
            return None
        try:
            progress = await self._run_library_service_call(
                get_progress,
                mode="local",
                media_id=self._required_library_media_backing_id(media_id),
                isolate_in_worker=True,
            )
        except Exception:
            logger.warning("Failed to load Library media reading progress.")
            return None
        return progress if isinstance(progress, Mapping) else None

    def _cache_library_media_reading_progress(
        self,
        request_generation: int,
        requested_id: str,
        progress: Mapping[str, Any] | None,
    ) -> bool:
        """Cache fetched progress only while its detail request still owns Reader."""
        pending = self._media_state.reader_session.pending_request
        if (
            pending is None
            or pending.generation != request_generation
            or pending.requested_id != requested_id
            or not isinstance(progress, Mapping)
        ):
            return False
        try:
            offset = (
                int(progress.get("scroll_x", 0)),
                int(progress.get("scroll_y", 0)),
            )
        except (TypeError, ValueError):
            return False
        self._media_state.read_scroll_by_id[requested_id] = offset
        # TASK-22210: the fetched value IS the durable row -- record it so a
        # later capture of the same offset skips its redundant write.
        self._media_state.progress_persisted_offsets[requested_id] = offset
        return True

    def _library_media_viewer_state_cached(
        self,
        detail: Mapping[str, Any] | None,
        *,
        arrival_note: str = "",
        backend: str = "local",
        canonical_id: str = "",
        force_raw: bool = False,
    ):
        """Memoized ``build_library_media_viewer_state`` per detail arrival.

        task-22208: the raw builder performs at least one O(document) string
        copy per call, and it used to run 2+ times per viewer sync (display
        state + the console-representation clause of the unchanged compare)
        on EVERY interaction -- traversal step, mode switch, More toggle,
        Escape. This memo bounds that to once per (detail arrival x build
        parameters), and because a no-change sync gets back the SAME state
        object, the sync's unchanged test can short-circuit on identity
        before ever falling back to the structural (content-memcmp) compare.

        Memo key and invalidation:
        * the detail OBJECT, by identity -- the detail is only replaced
          wholesale by ``_refresh_library_media_detail``'s settle (a fresh
          dict per fetch) or cleared to None, never mutated in place, so a
          new arrival (including an edit's refetch) always misses and
          rebuilds; a None detail memoizes the empty state the same way;
        * ``arrival_note`` / ``backend`` / ``canonical_id`` / ``force_raw``
          -- the remaining builder inputs; the per-detail entry dict is
          reset whenever the detail identity changes, so it holds at most
          the couple of parameter combinations live for one arrival.

        Known consequence, accepted by design: the "Updated: <age>" relative
        label freezes for the lifetime of one detail arrival (the raw
        builder stamps it from ``now`` per call). Recomputing it per sync is
        what the memo exists to stop -- and under the task-21116 compare a
        ticked-over age label would otherwise force a FULL document
        recompose just to repaint one metadata line.

        Args:
            detail: The loaded detail mapping, or None for the empty state.
            arrival_note: One-shot context line (see the raw builder).
            backend: Provenance backend displayed by Reader Info.
            canonical_id: Stable backend-qualified id override.
            force_raw: Force ``is_markdown`` False (external/server details
                render raw); folded into the memo so the replace also
                happens once per arrival.

        Returns:
            The memoized immutable viewer state.
        """
        if self._media_state.viewer_state_memo_detail is not detail:
            self._media_state.viewer_state_memo_detail = detail
            self._media_state.viewer_state_memo_states = {}
        key = (arrival_note, backend, canonical_id, force_raw)
        states = self._media_state.viewer_state_memo_states
        state = states.get(key)
        if state is None:
            state = build_library_media_viewer_state(
                detail,
                arrival_note=arrival_note,
                backend=backend,
                canonical_id=canonical_id,
            )
            if force_raw:
                state = dataclasses.replace(state, is_markdown=False)
            state = dataclasses.replace(
                state, **self._library_media_speaker_rename_facts(detail)
            )
            states[key] = state
        return state

    def _library_media_speaker_rename_facts(
        self, detail: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """TASK-31745: the selected item's meeting speaker-rename facts.

        Resolved on the memo MISS above (once per detail arrival x build
        parameters), never per sync: the legend rows parse the whole
        ``transcript.jsonl``, which is the per-interaction cost class
        task-22208 exists to keep off this path. A rename re-fetches the
        detail, so the memo's own invalidation keeps the labels fresh.

        Args:
            detail: The detail this state is being built for. ``None`` is the
                EMPTY state -- nothing is on screen to rename -- and the
                reader discards the legend for it anyway, so the whole
                ``transcript.jsonl`` parse is skipped (final review M1).

        Returns:
            The ``can_rename_speakers``/``speaker_legend_rows`` fields, ready
            for ``dataclasses.replace``.
        """
        if detail is None:
            return {"can_rename_speakers": False, "speaker_legend_rows": ()}
        if self._media_state.reader_session.external_detail:
            # A server item is being read; the local selection's id says
            # nothing about it, and nothing local is renameable from here.
            return {"can_rename_speakers": False, "speaker_legend_rows": ()}
        db = getattr(self.app_instance, "media_db", None)
        backing_id = self._library_media_selected_backing_id()
        if not self._library_media_can_rename_speakers(db, backing_id):
            return {"can_rename_speakers": False, "speaker_legend_rows": ()}
        try:
            rows = tuple(_meeting_speaker_legend_rows(db, backing_id))
        except Exception:  # noqa: BLE001 - a bad read just means no legend
            rows = ()
        return {"can_rename_speakers": bool(rows), "speaker_legend_rows": rows}

    def _capture_library_media_loaded_progress(self) -> None:
        """Snapshot and queue persistence of the local content body's offset.

        TASK-22210: this fires on every traversal step and mode switch, so
        the write itself is deduplicated (an offset already durable or
        already queued is skipped) and coalesced (one serial drainer keeps
        only each item's latest value) instead of spawning one SQLite
        writer per call.
        """
        session = self._media_state.reader_session
        loaded_id = session.loaded_id
        # task-28026: only the Read tab's content body carries transcript
        # reading progress. The Analysis tab reuses the same
        # #library-media-viewer-content id, so a capture taken in any other
        # mode would persist an unrelated scroll offset as transcript progress.
        if (
            session.external_detail
            or session.mode != "read"
            or loaded_id is None
            or not loaded_id.startswith("local:media:")
        ):
            return
        try:
            body = self.query_one(
                "#library-media-viewer-content", LibraryMediaContentBody
            )
        except (NoMatches, QueryError):
            return
        content = body.scroller
        offset = (int(content.scroll_x), int(content.scroll_y))
        self._media_state.read_scroll_by_id[loaded_id] = offset
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        update_progress = getattr(service, "update_reading_progress", None)
        if not callable(update_progress) or session.loaded_backing_id is None:
            return
        self._queue_library_media_progress_write(
            loaded_id, session.loaded_backing_id, offset
        )

    def _library_media_progress_write_is_current(
        self, canonical_id: str, offset: tuple[int, int]
    ) -> bool:
        """True when ``offset`` already matches the newest known write intent.

        Precedence mirrors write recency: a queued value supersedes the
        in-flight one, which supersedes the last durably persisted one --
        so an equal older value never masks a newer pending write.
        """
        pending = self._media_state.progress_pending_writes.get(canonical_id)
        if pending is not None:
            return pending[1] == offset
        inflight = self._media_state.progress_inflight_write
        if inflight is not None and inflight[0] == canonical_id:
            return inflight[2] == offset
        return self._media_state.progress_persisted_offsets.get(canonical_id) == offset

    def _queue_library_media_progress_write(
        self, canonical_id: str, backing_id: int | str, offset: tuple[int, int]
    ) -> None:
        """Coalesce progress writes to the latest per-item value, one drainer.

        Last-write-wins coalescing, NOT ``exclusive=True``: cancelling an
        in-flight ``to_thread`` writer leaves the durable outcome unknown
        (the abandoned thread may still commit after its successor -- the
        task-1541 lesson). Keying pending values per item means a slow
        drain never drops a different item's final position either.
        """
        if self._library_media_progress_write_is_current(canonical_id, offset):
            return
        self._media_state.progress_pending_writes[canonical_id] = (
            backing_id,
            offset,
        )
        worker = self._media_state.progress_write_worker
        if not self.is_attached or (worker is not None and not worker.is_finished):
            return
        self._media_state.progress_write_worker = self.run_worker(
            self._drain_library_media_progress_writes(),
            group="library_media_reading_progress",
        )

    async def _drain_library_media_progress_writes(self) -> None:
        """Serialize progress writes while retaining each item's latest value."""
        while self._media_state.progress_pending_writes:
            canonical_id, (backing_id, offset) = next(
                iter(self._media_state.progress_pending_writes.items())
            )
            del self._media_state.progress_pending_writes[canonical_id]
            self._media_state.progress_inflight_write = (
                canonical_id,
                backing_id,
                offset,
            )
            try:
                persisted = await self._write_library_media_loaded_progress(
                    backing_id, offset
                )
            finally:
                self._media_state.progress_inflight_write = None
            if persisted:
                self._media_state.progress_persisted_offsets[canonical_id] = offset

    async def _write_library_media_loaded_progress(
        self, backing_id: int | str | None, offset: tuple[int, int]
    ) -> bool:
        """Persist a scroll snapshot already fenced to one loaded identity.

        Returns:
            True only when the service call completed; a failed write stays
            un-recorded so a later capture of the same offset retries it.
        """
        if backing_id is None:
            return False
        service = getattr(self.app_instance, "media_reading_scope_service", None)
        update_progress = getattr(service, "update_reading_progress", None)
        if not callable(update_progress):
            return False
        try:
            await self._run_library_service_call(
                update_progress,
                mode="local",
                media_id=backing_id,
                progress_data={"scroll_x": offset[0], "scroll_y": offset[1]},
                isolate_in_worker=True,
            )
        except Exception:
            logger.warning("Failed to persist Library media reading progress.")
            return False
        return True

    def _restore_library_media_loaded_progress(self, expected_id: str) -> None:
        """Restore the local content offset once its body has laid out.

        task-31968: the rendered Markdown body parses in an executor and
        mounts its blocks across later refreshes (Textual's
        ``Markdown.update``), so the scroll container's ``max_scroll_y`` can
        still be 0 when this first runs on the viewer's post-recompose hook.
        A single deferred ``scroll_to`` then applies against an unlaid (or
        still-short) body, clamps the saved offset to the top, and never
        re-applies once the body grows -- the reader loses its place on a
        mode change. So apply immediately, and while the offset has not
        landed on the laid-out body, re-apply after the next refresh until it
        does (or the bounded budget proves it genuinely cannot).

        This stays task-31954's ONE restore owner: the settle-and-re-apply is
        an inner continuation of this single call, not a second scheduler --
        it never re-enters this method, so ``_library_media_progress_restored_id``
        is still claimed exactly once (by the mode handler) and this restore
        is still invoked exactly once per owner.
        """
        session = self._media_state.reader_session
        if session.external_detail or session.loaded_id != expected_id:
            return
        offset = self._media_state.read_scroll_by_id.get(expected_id)
        if offset is None:
            return

        def settle(remaining: int, unlaid: int) -> None:
            # A newer navigation may have superseded this restore while the
            # body was still laying out; only the loaded owner may land.
            if self._media_state.reader_session.loaded_id != expected_id:
                return
            try:
                body = self.query_one(
                    "#library-media-viewer-content", LibraryMediaContentBody
                )
            except (NoMatches, QueryError):
                return
            scroller = body.scroller
            # ``immediate=True`` so the clamp happens now against the current
            # layout -- that synchronous outcome is what lets the guard below
            # tell an unlaid body (offset clamped short) from a landed one.
            scroller.scroll_to(
                x=offset[0], y=offset[1], animate=False, force=True, immediate=True
            )
            if offset[1] <= 0 or int(scroller.scroll_y) >= offset[1]:
                return
            if scroller.max_scroll_y <= 0:
                # TASK-34000.25: NOTHING is laid out yet, so this pass says
                # nothing about the body's final height and must not spend
                # the layout budget. ``call_after_refresh`` is two message
                # hops, not a layout pass: on the rail-return path all of
                # task-31968's eight re-applies -- and 48 when the budget
                # was simply raised -- ran on the same unindexed Raw view
                # before its first Resize built the wrap index (measured in
                # the TASK-34000.25 probe), and the offset stayed at the
                # top. So the continuation waits on the body's LAYOUT
                # signal (``run_when_laid_out``: the Raw view's index build,
                # or the Markdown's last mounted batch), bounded so a body
                # that never lays out (an empty item) still ends the chain.
                # Still this one owner's inner continuation, not a second
                # scheduler: nothing here re-claims the restore id.
                if unlaid > 0:
                    body.run_when_laid_out(partial(settle, remaining, unlaid - 1))
                return
            if remaining > 0:
                self.call_after_refresh(settle, remaining - 1, unlaid)

        settle(8, _MEDIA_PROGRESS_RESTORE_LAYOUT_SIGNALS)

    def _library_media_content_matches(self) -> tuple[int, ...]:
        """Return the open item's matching line indexes for the active query.

        task-22209: this used to run per Prev/Next click -- a full content
        copy out of ``build_library_media_viewer_state`` plus a full
        ``find_content_matches`` scan -- for a document and a query that
        had not changed since the previous click. The result now lives in a
        one-slot memo.

        Memo key, and why each part is in it:

        * the DETAIL OBJECT, by identity -- it is the document. A detail is
          only ever replaced wholesale (a settling fetch builds a fresh
          dict) or cleared to None, never mutated in place, so a new
          arrival always misses. Arrow-key traversal swaps the document
          while a submitted query stays live (only a row *press* blanks the
          query), so this component is load-bearing, not defensive.
        * the QUERY -- the same document answers differently per needle.

        ``match_index`` is deliberately NOT in the key: navigation moves
        the index over a match list that does not change.

        Returns:
            Ascending source-line indexes of the matching lines; empty when
            no item is open, the query is blank, or nothing matches.
        """
        detail = (
            self._media_state.detail
            if isinstance(self._media_state.detail, Mapping)
            else None
        )
        if detail is None:
            # Nothing to search -- and dropping the entry here means the
            # first lookup after a reader exit that cleared the detail
            # (rail switch, delete) releases the PREVIOUS document instead
            # of pinning its content behind the memo.
            self._media_state.content_match_memo = None
            return ()
        query = self._media_state.content_query
        # task-28026: the Analysis tab searches the analysis text; every other
        # mode searches the transcript. Mode is part of the memo key.
        mode = self._media_state.reader_session.mode
        memo = self._media_state.content_match_memo
        if (
            memo is not None
            and memo[0] is detail
            and memo[1] == query
            and memo[3] == mode
        ):
            return memo[2]
        # task-22208 memoizes the viewer state per detail arrival; going
        # through it keeps this memo's miss path from re-copying the whole
        # document that 22208 already built for this same arrival.
        viewer_state = self._library_media_viewer_state_cached(detail)
        corpus = viewer_state.analysis if mode == "analysis" else viewer_state.content
        matches = find_content_matches(corpus, query)
        self._media_state.content_match_memo = (detail, query, matches, mode)
        return matches

    # -- TASK-36952.3.7 movers (23), byte-for-byte but for ruling R2(a)'s four
    # -- `self._screen in <widget>.ancestors` tokens, original file order --
    def _library_media_settlement_tree(
        self,
    ) -> tuple[LibraryBrowseReaderShell, Vertical, LibraryMediaRowScroll] | None:
        """Return the current attached Media shell, Items host, and row owner."""
        try:
            shell = self.query_one(
                ".library-media-route",
                LibraryBrowseReaderShell,
            )
            items_host = self.query_one("#library-canvas", Vertical)
            owner = self.query_one(
                "#library-media-row-scroll",
                LibraryMediaRowScroll,
            )
        except (NoMatches, QueryError):
            return None
        if not (shell.is_attached and items_host.is_attached and owner.is_attached):
            return None
        if items_host not in owner.ancestors or shell not in items_host.ancestors:
            return None
        if self._screen not in shell.ancestors:
            return None
        return shell, items_host, owner

    def _library_media_return_candidate(
        self,
        receipt: _LibraryMediaReturnReceipt | None,
    ) -> bool:
        """Return whether one retained receipt can enter Media settlement."""
        return bool(
            receipt is not None
            and receipt.final_focus_policy in {"row", "control"}
            and receipt.scroll_offset is not None
            and receipt.scroll_offset[0] >= 0
            and receipt.scroll_offset[1] >= 0
        )

    def _library_media_focus_target_matches_receipt(
        self,
        target: Widget,
        receipt: _LibraryMediaReturnReceipt,
        stable_id: str,
    ) -> bool:
        """Return whether a guarded target satisfies one receipt's policy."""
        if not target.is_attached or self._screen not in target.ancestors:
            return False
        target_is_semantic_row = bool(
            target.has_class("library-media-row")
            and str(getattr(target, "media_id", "") or "") == stable_id
        )
        if receipt.final_focus_policy == "row":
            if target_is_semantic_row:
                return True
            revised = bool(
                receipt.content_signature != self._library_media_content_signature()
                or receipt.layout_signature != self._library_media_layout_signature()
            )
            return revised and bool(
                target.has_class("library-media-row")
                or target.id
                in {
                    "library-media-trash-open",
                    "library-media-type-filter",
                    "library-media-empty-import",
                }
            )
        if (
            receipt.final_focus_policy == "control"
            and receipt.final_focus_identity
            and target.id == receipt.final_focus_identity
        ):
            return True
        responsive_layout_revised = bool(
            receipt.layout_signature != self._library_media_layout_signature()
        )
        return responsive_layout_revised and bool(
            target_is_semantic_row
            or target.id
            in {
                "library-media-trash-open",
                "library-media-type-filter",
                "library-media-empty-import",
            }
        )

    def _arm_library_media_return_settlement(
        self,
        receipt: _LibraryMediaReturnReceipt,
        *,
        consume_latest_geometry: bool = True,
    ) -> _LibraryMediaReturnSettlement | None:
        """Create current-owner authority and optionally consume ready geometry."""
        if (
            not self._library_pending_list_entry_focus
            or self._library_pending_list_entry_media_return is not receipt
            or not self._library_media_return_candidate(receipt)
            or self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
            or self._media_state.view != "list"
            or not self._library_media_live_focus_is_allowed(
                self._library_pending_list_entry_focus_anchor,
                receipt.stable_id,
            )
        ):
            self._media_state.return_settlement = None
            return None
        tree = self._library_media_settlement_tree()
        if tree is None:
            self._media_state.return_settlement = None
            return None
        shell, items_host, owner = tree
        self._adopt_library_media_row_owner(owner)
        if (
            receipt.final_focus_policy == "row"
            and not self._library_media_exact_return_candidate(receipt)
            and not self._library_media_semantic_row_is_current(receipt, items_host)
        ):
            # A revised list that removed the semantic origin uses the
            # established retained-row/recovery focus path. It cannot mint a
            # geometry settlement whose row identity is already gone.
            self._media_state.return_settlement = None
            return None

        current = self._media_state.return_settlement
        if current is not None:
            if self._library_media_request_matches_current_authority(
                current,
                receipt,
                tree,
            ):
                latest = owner.latest_geometry
                if consume_latest_geometry and latest is not None:
                    self._settle_library_media_return_from_geometry(
                        current,
                        owner,
                        latest,
                    )
                return self._media_state.return_settlement
            # A request that lost any non-geometry fence cannot renew itself
            # from the geometry event it was waiting for. Real replacement or
            # presentation seams clear the old request before arming authority
            # for their current tree.
            self._media_state.return_settlement = None
            return None

        last_success = self._media_state.last_successful_settlement
        if (
            last_success is not None
            and self._library_media_request_matches_current_authority(
                last_success[0],
                receipt,
                tree,
            )
            and last_success[2] == self._library_media_content_signature()
            and last_success[3] == self._library_media_layout_signature()
        ):
            return None

        self._media_state.return_request_id += 1
        owner_identity = id(owner)
        floor = (
            self._media_state.geometry_floor
            if self._media_state.geometry_floor_owner_identity == owner_identity
            else 0
        )
        request = _LibraryMediaReturnSettlement(
            request_id=self._media_state.return_request_id,
            receipt=receipt,
            final_focus_policy=receipt.final_focus_policy,
            final_focus_identity=receipt.final_focus_identity,
            focus_intent_generation=self._notes_state.focus_intent_generation,
            compose_generation=self._library_compose_generation,
            media_lifecycle_generation=self._media_state.lifecycle_generation,
            presentation_epoch=self._media_state.presentation_epoch,
            content_signature=self._library_media_content_signature(),
            layout_signature=self._library_media_layout_signature(),
            route_identity=self._library_entry_route_key(),
            media_view_identity=self._media_state.view,
            shell_identity=id(shell),
            items_host_identity=id(items_host),
            owner_identity=owner_identity,
            exclusive_geometry_floor=floor,
            focus_anchor=self._library_pending_list_entry_focus_anchor,
        )
        self._media_state.return_settlement = request
        self._media_state.last_exact_settlement = None
        self._media_state.last_successful_settlement = None
        self._media_state.last_settlement_attempt = None
        self._media_state.last_settlement_outcome = None
        self._bind_library_media_settlement_deadline(request.request_id)
        latest = owner.latest_geometry
        if consume_latest_geometry and latest is not None and latest.revision > floor:
            self._settle_library_media_return_from_geometry(request, owner, latest)
        return self._media_state.return_settlement

    def _resolve_library_media_settlement_target(
        self,
        request: _LibraryMediaReturnSettlement,
        items_host: Vertical,
        *,
        revised: bool,
        responsive_layout_revised: bool,
    ) -> tuple[Widget, bool] | None:
        """Resolve final semantic/control focus before settlement mutation."""
        rows = [
            row
            for row in self.query(".library-media-row")
            if row.is_attached and items_host in row.ancestors
        ]
        semantic_row = _media_row_by_id(rows, request.receipt.stable_id)
        if request.final_focus_policy == "row":
            if request.content_signature != request.receipt.content_signature:
                # A retiring page can report Resize before its replacement mounts.
                _, accepted_ids = request.content_signature
                mounted_ids = tuple(getattr(row, "media_id", None) for row in rows)
                if mounted_ids != accepted_ids:
                    return None
            if semantic_row is not None:
                return semantic_row, False
            if not revised:
                return None
            if rows:
                return rows[0], True

        else:
            control: Widget | None = None
            identity = request.final_focus_identity
            if identity:
                try:
                    candidate = self.query_one(f"#{identity}", Widget)
                except (NoMatches, QueryError):
                    pass
                else:
                    if (
                        candidate.is_attached
                        and self._screen in candidate.ancestors
                        and candidate.display
                        and candidate.can_focus
                        and not bool(getattr(candidate, "disabled", False))
                    ):
                        control = candidate
            if semantic_row is None:
                if not revised:
                    return None
                if rows:
                    return rows[0], True
            elif control is not None:
                return control, False
            if semantic_row is not None and not responsive_layout_revised:
                return None
            if semantic_row is not None:
                return semantic_row, True
        for selector in (
            "#library-media-trash-open",
            "#library-media-type-filter",
            "#library-media-empty-import",
        ):
            try:
                fallback = self.query_one(selector, Widget)
            except (NoMatches, QueryError):
                continue
            if (
                fallback.is_attached
                and fallback.display
                and fallback.can_focus
                and not bool(getattr(fallback, "disabled", False))
            ):
                return fallback, True
        return None

    def _commit_library_media_return(
        self,
        request: _LibraryMediaReturnSettlement,
        owner: LibraryMediaRowScroll,
        geometry: LibraryMediaRowGeometry,
        desired: tuple[int, int],
        outcome: _LibraryMediaSettlementOutcome,
        *,
        allow_reused_geometry: bool = False,
    ) -> bool:
        """Transactionally apply scroll, guarded focus, and terminal outcome."""
        tree = self._library_media_settlement_tree()
        receipt = self._library_pending_list_entry_media_return
        if (
            tree is None
            or receipt is None
            or tree[2] is not owner
            or not self._library_media_request_matches_current_authority(
                request,
                receipt,
                tree,
            )
        ):
            return False
        current_content_signature = self._library_media_content_signature()
        current_layout_signature = self._library_media_layout_signature()
        responsive_layout_revised = bool(
            receipt.layout_signature != current_layout_signature
        )
        revised = bool(
            responsive_layout_revised
            or receipt.content_signature != current_content_signature
        )
        resolved = self._resolve_library_media_settlement_target(
            request,
            tree[1],
            revised=revised,
            responsive_layout_revised=responsive_layout_revised,
        )
        if resolved is None:
            return False
        target, focus_fallback = resolved
        if not self._library_media_live_focus_is_allowed(
            request.focus_anchor,
            receipt.stable_id,
            target,
        ):
            return False
        last_attempt = self._media_state.last_settlement_attempt
        if (
            not allow_reused_geometry
            and last_attempt is not None
            and last_attempt[0] == request.request_id
            and last_attempt[1] >= geometry.revision
        ):
            return False

        pre_scroll = (int(owner.scroll_x), int(owner.scroll_y))
        pre_focus = self.focused
        pre_selected_id = self._media_state.selected_media_id
        pre_outcome = self._media_state.last_settlement_outcome
        committed = False
        self._media_state.last_settlement_attempt = (
            request.request_id,
            geometry.revision,
        )
        try:
            owner.scroll_to(
                x=desired[0],
                y=desired[1],
                animate=False,
                force=True,
                immediate=True,
            )
            if (int(owner.scroll_x), int(owner.scroll_y)) == desired and (
                self._library_media_live_focus_is_allowed(
                    request.focus_anchor,
                    request.receipt.stable_id,
                    target,
                )
            ):
                self._library_notes_programmatic_focus_target = target
                self.set_focus(target, scroll_visible=False)
                committed = bool(
                    self.focused is target
                    and (int(owner.scroll_x), int(owner.scroll_y)) == desired
                    and self._media_state.selected_media_id == pre_selected_id
                )
                if committed:
                    if (
                        request.final_focus_policy == "control"
                        and focus_fallback
                        and desired == receipt.scroll_offset
                    ):
                        outcome = "exact-scroll-focus-fallback"
                    if outcome in {
                        "exact-settled",
                        "exact-scroll-focus-fallback",
                    }:
                        self._media_state.last_exact_settlement = (
                            request,
                            geometry.revision,
                        )
                    self._media_state.last_settlement_outcome = (
                        request.request_id,
                        outcome,
                        geometry.revision,
                    )
                    self._media_state.last_successful_settlement = (
                        request,
                        geometry.revision,
                        current_content_signature,
                        current_layout_signature,
                    )
                    self._media_state.successful_focus_ownership = (
                        _LibraryMediaSuccessfulFocusOwnership(
                            request=request,
                            outer_generation=self._library_list_entry_focus_generation,
                            selected_media_id=pre_selected_id,
                            target=target,
                        )
                        if outcome == "exact-settled"
                        else None
                    )
                    self._media_state.return_settlement = None
        finally:
            self._library_notes_programmatic_focus_target = None
            if not committed:
                owner.scroll_to(
                    x=pre_scroll[0],
                    y=pre_scroll[1],
                    animate=False,
                    force=True,
                    immediate=True,
                )
                valid_pre_focus = bool(
                    pre_focus is not None
                    and pre_focus.is_attached
                    and self._screen in pre_focus.ancestors
                )
                if self.focused is not pre_focus:
                    self.set_focus(
                        pre_focus if valid_pre_focus else None,
                        scroll_visible=False,
                    )
                self._media_state.selected_media_id = pre_selected_id
                self._media_state.last_settlement_outcome = pre_outcome
        if committed:
            # Keep the existing one-event guard for the queued Focus bubble;
            # every failed path leaves it cleared by the finally block above.
            self._library_notes_programmatic_focus_target = target
        return committed

    def _reconcile_library_media_stage_presentation(self) -> bool:
        """Equality-reconcile the mounted Media stage; return whether it changed."""
        try:
            self.query_one(".library-media-route", LibraryBrowseReaderShell)
            shell_grid = self.query_one("#library-shell-grid", Widget)
        except (NoMatches, QueryError):
            return False
        changed = self._project_library_media_stage_classes(shell_grid)
        if changed:
            self.refresh(layout=True)
        return changed

    def _restore_library_media_reader_width_on_open(self, *, keep_items_stage: bool = False) -> None:
        """Reclaim the Reader's width when an item opens (task-31979).

        Selecting an item flips the view to the viewer, so the list-view
        widening -- which hands the empty Reader's columns to the Items list --
        must be undone. Patched straight onto the shell so it does NOT advance
        the presentation epoch or re-arm return settlement: the full resolver
        sync (``_sync_library_media_reader_layout_from_shell``) does both, and
        doing either mid-open corrupts the media-return settlement fence.
        """
        try:
            shell = self.query_one(".library-media-route", LibraryBrowseReaderShell)
        except (NoMatches, QueryError):
            return
        if not self._library_adaptive_reader_allocation_is_current(shell):
            return
        prev = self._media_state.reader_layout
        layout = resolve_media_reader_layout(
            shell.region.width,
            self._media_state.reader_preferences,
            previous=prev,
            priority="items" if keep_items_stage and prev.items_open and prev.reader_width == 0 else None,
            reader_has_item=self._media_state.view == _MEDIA_VIEW_VIEWER,
        )
        if layout == prev:
            return
        shell.sync_layout(layout)
        self._media_state.reader_layout = layout
        self._sync_library_media_rail_return(layout, shell.region.width)

    def _library_media_rail_return_visible(
        self, layout: MediaReaderEffectiveLayout, width: int
    ) -> bool:
        """Whether the Media stage needs its own named way back to the rail.

        task-32065: below the ordinary single-stage floor the Library pane
        cannot be co-present, so the rail is otherwise reachable only through
        a one-cell grip that says nothing about where it leads. Above the
        floor the rail is one pane away and the control would be noise.

        Args:
            layout: The layout the shell is showing.
            width: The shell's width in cells; a not-yet-measured 0 is not an
                emergency (``ordinary_emergency_required`` rejects it).

        Returns:
            Whether the "‹ Library" control belongs on screen.
        """
        return (
            width > 0
            and not layout.library_open
            and layout.items_open
            and ordinary_emergency_required(width)
        )

    def _build_library_media_rail_return(self) -> Button:
        """Build the Media stage's named way back to the rail (task-32065).

        One builder for both the compose and the remount below, so the label
        (and its ASCII fallback), the id and the initial visibility cannot
        drift apart.

        Returns:
            The "‹ Library" control, already showing or hidden.
        """
        control = Button(
            "< Library" if ascii_glyph_mode() else "‹ Library",
            id="library-media-rail-return",
            classes="library-canvas-action",
            compact=True,
        )
        control.display = self._library_media_rail_return_visible(
            self._media_state.reader_layout, self.size.width
        )
        return control

    def _sync_library_media_rail_return(
        self, layout: MediaReaderEffectiveLayout, width: int
    ) -> None:
        """Patch the "‹ Library" control's visibility in place (task-32065).

        Args:
            layout: The layout just applied to the shell.
            width: The shell's settled width in cells.
        """
        visible = self._library_media_rail_return_visible(layout, width)
        controls = self.query("#library-media-rail-return")
        if controls:
            controls.first(Button).display = visible
            return
        if not visible:
            return
        # Fix round 1: every route swap replaces the WHOLE child list of
        # ``#library-canvas`` (four sites do ``remove_children(host.children)``
        # then mount the new route), so this control is detached with the
        # outgoing canvas -- live at 60x24 the second visit to Media had the
        # list but no way back. The ordinary shell escapes that by nesting its
        # route in ``#library-canvas-route-content``; the Media items host has
        # no such wrapper, so the control puts itself back instead.
        try:
            host = self.query_one("#library-canvas", Vertical)
        except (NoMatches, QueryError):
            return
        host.mount(self._build_library_media_rail_return(), before=0)

    @on(Button.Pressed, "#library-media-rail-return")
    def handle_library_media_rail_return(self, event: Button.Pressed) -> None:
        """Reopen the Library pane through the grip's own seam (task-32065).

        Args:
            event: The ``Button.Pressed`` from the "‹ Library" control; stopped
                here so the canvas-action handlers do not also see it.
        """
        event.stop()
        self.action_library_narrow_stage_return()

    def _sync_library_media_reader_layout_from_shell(
        self,
        priority: Literal["library", "items"] | None = None,
        focus_intent: tuple[Widget, int] | None = None,
    ) -> None:
        """Resolve the settled Media shell width and patch geometry in place."""
        try:
            shell = self.query_one(".library-media-route", LibraryBrowseReaderShell)
        except (NoMatches, QueryError):
            return
        width = shell.region.width
        if not self._library_adaptive_reader_allocation_is_current(shell):
            return
        if (
            priority is None
            and self._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
            and self._media_state.view == "trash"
            and self._media_state.reader_preferences.items_open
            and not (
                self._media_state.reader_layout.priority_pane == "library"
                and self._media_state.reader_preferences.library_open
            )
        ):
            # Trash is an Items surface. At the compact allocation the reader
            # otherwise consumes every cell after a screen recompose, even
            # though the user's Items preference remains open. Reassert that
            # existing preference as layout priority. A still-requested,
            # explicitly prioritized Library pane wins until it is collapsed;
            # an explicit Items close flips that preference first too.
            priority = "items"
        previous = self._media_state.reader_layout
        # ``__init__`` resolves a zero-width sentinel before Textual has
        # assigned the mounted shell its first real region. Treating that
        # sentinel as a genuine previous layout lets hysteresis preserve its
        # necessarily-collapsed panes at borderline usable widths forever.
        # The first settled measurement has no user-visible prior layout, so
        # resolve it without hysteresis; subsequent measurements keep the
        # normal anti-flap behavior.
        if (
            previous.reader_width == 0
            and previous.library_width == 0
            and previous.items_width == 0
        ):
            previous = None
        layout = resolve_media_reader_layout(
            width,
            self._media_state.reader_preferences,
            previous=previous,
            priority=priority,
            # task-31979: only the viewer shows a real document; in the list
            # and trash views the Reader holds just its placeholder, so its
            # width goes to the Items list to stop long titles truncating.
            reader_has_item=self._media_state.view == _MEDIA_VIEW_VIEWER,
        )
        layout_changed = layout != self._media_state.reader_layout
        focused = self.focused
        if focus_intent is not None and (
            focus_intent[1] == self._notes_state.focus_intent_generation
            or self._notes_state.resize_settling
        ):
            focused = focus_intent[0]
        hidden_focus_target: tuple[Widget, Widget] | None = None
        for now_open, pane, grip in (
            (
                layout.library_open,
                shell.library,
                shell.library_grip,
            ),
            (
                layout.items_open,
                shell.items,
                shell.items_grip,
            ),
        ):
            if (
                not now_open
                and focused is not None
                and (focused is pane or pane in focused.ancestors)
            ):
                hidden_focus_target = (focused, grip)
                break
        generation = self._notes_state.focus_intent_generation
        if layout_changed:
            tree = self._library_media_settlement_tree()
            self._advance_library_media_presentation_epoch(
                tree[2] if tree is not None else None,
                rearm=False,
            )
        shell.sync_layout(layout)
        self._media_state.reader_layout = layout
        self._sync_library_media_rail_return(layout, width)
        if layout_changed:
            receipt = self._library_pending_list_entry_media_return
            if self._library_media_return_candidate(receipt):
                self._arm_library_media_return_settlement(receipt)
            # task-31272: the Reader's "‹ Back" control and its Escape chip
            # both derive from this layout, and the first settled
            # measurement always arrives AFTER the viewer was composed
            # against __init__'s zero-width sentinel. The viewer sync is a
            # no-op unless a compose input genuinely changed. Gated on the
            # viewer being MOUNTED: ``_sync_library_media_viewer_or_
            # recompose`` falls back to a whole-screen recompose when it is
            # not, which task-21116 pins to zero on this path.
            if (
                self._media_state.view == _MEDIA_VIEW_VIEWER
                and self._mounted_library_media_viewer() is not None
            ):
                self._sync_library_media_viewer_or_recompose()
        if hidden_focus_target is not None:
            self._focus_library_media_grip_if_current(
                generation,
                *hidden_focus_target,
            )
        elif (
            layout.items_open
            and self._library_pending_list_entry_focus
            and not self._library_media_return_candidate(
                self._library_pending_list_entry_media_return
            )
            and (
                self._library_pending_list_entry_media_return is not None
                or focused is None
                or not focused.has_class("library-media-row")
            )
        ):
            # Reapply only when focus has not already landed on a Media row,
            # and cross one refresh so the Items host has final geometry.
            self.call_after_refresh(
                self._focus_library_list_entry_if_current,
                self._library_list_entry_focus_generation,
            )

    def _focus_library_media_grip_if_current(
        self,
        generation: int,
        hidden_focus: Widget,
        grip: Widget,
    ) -> None:
        """Move focus only when no newer user focus intent superseded resize."""
        if (
            generation != self._notes_state.focus_intent_generation
            and not self._notes_state.resize_settling
        ):
            return
        focused = self.focused
        if focused is hidden_focus or focused is None or not focused.display:
            self.set_focus(grip, scroll_visible=False)

    def _library_media_empty_list_fallback_target(self) -> Widget | None:
        """The control an EMPTY Media list can hand keyboard focus to.

        The first of the candidates below that is both present and
        enabled, or ``None`` when the page offers none. One owner for both
        readers: ``_focus_library_list_entry`` lands on it, and
        ``_library_focus_channel_owns_this_window`` asks whether there is
        anything to land on at all, so the answer has to be the same in
        both places or the seam stands down for a channel that never
        arrives (Qodo #2483).

        task-32213 changed the shape of this question. The empty page used
        to compose NONE of the four recovery controls on a filter MISS --
        the canvas returned right after its query-echoing status line --
        and the whole point of the shared owner was to say "nothing to
        land on" there. The toolbar now survives that page, so
        ``#library-media-type-filter`` is always present and enabled on it
        (``fresh_zero`` excludes ``mutation_action_reason``, so
        ``_gate_mutation_action`` never disables it) and this helper no
        longer returns ``None`` for a Media miss.

        That would have landed entry focus on ``type:`` -- the facet the
        user did NOT type into, and the same symptom task-32214 was filed
        for. The intent recorded here still stands: with a query in force
        the filter ``Input`` is the right place to retype, so it LEADS the
        list rather than being left to the shared seam. ``#library-media-
        filter-clear`` is still deliberately not a candidate: Clear
        discards the query rather than letting the user fix it. TASK-40293:
        the page's one recovery action leads ``type:``, which is last.
        """
        selectors = (
            "#library-media-empty-clear-type",
            "#library-media-empty-import",
            "#library-media-retry",
            "#library-media-type-filter",
        )
        applied = self._library_media_browse_controller.applied_scope
        if applied is not None and applied.query:
            selectors = ("#library-media-filter", *selectors)
        for selector in selectors:
            try:
                control = self.query_one(selector, Widget)
            except (NoMatches, QueryError):
                continue
            if getattr(control, "_pruning", False):
                # TASK-34000.26 (fix round 1, M-4): a canvas recompose has
                # already marked this control for removal. It is still the
                # PREFERRED control, so stop here rather than fall through
                # to a lower-preference one; the caller sees ``_pruning``
                # and retries against the replacement (review S-10).
                return control
            if not getattr(control, "disabled", False):
                return control
        return None

    def _sync_library_media_surfaces_or_recompose(self) -> None:
        """Patch the mounted Reader and the Items rows in place, else recompose.

        The shared tail of the two Media sync seams (task-28009 review M-3).
        A viewer-scoped sync that succeeds must repaint the Items rows beside
        it too: the row's review-state slot moves on a done mark that loads no
        new item (`m`, and the final `]` completion gesture). A viewer that is
        gone, or a sync that reports nothing patched, falls back to the
        whole-screen recompose, which rebuilds both surfaces anyway.
        """
        viewer = self._mounted_library_media_viewer()
        if viewer is None or not self._sync_library_media_viewer_state(viewer):
            if getattr(self, "_library_canvas_projection_depth", 0) > 0:
                # task-31249: the M3 suppression (see ``_sync_library_canvas``):
                # a projection -- the canvas-child swap or the structural
                # screen recompose it falls back to -- owns the surface
                # across its awaits, and this seam's whole-screen fallback
                # would fire a second rebuild racing it. Safe rather than
                # lossy for the same reason: the projection rebuilds the
                # destination from CURRENT screen state, and the pending
                # flag replays this sync's state once it settles.
                self._library_canvas_resync_pending = True
                return
            self.refresh(recompose=True)
            return
        try:
            canvas = self.query_one("#library-media-canvas", LibraryMediaCanvas)
        except (NoMatches, QueryError):
            return
        canvas.apply_reader_state(self._build_library_media_state())

    def _library_media_content_signature(self) -> tuple[object, ...]:
        """Return applied normal-Media scope plus ordered stable row IDs."""
        controller = self._library_media_browse_controller
        return (
            controller.applied_scope,
            tuple(str(item["id"]) for item in controller.retained_items),
        )

    def _library_media_layout_signature(self) -> tuple[object, ...]:
        """Return terminal allocation plus pure effective Media pane layout.

        task-31979: derived from the canonical item-open reader width, not the
        live tracker's, so the empty-reader list widening -- a deterministic,
        reversible list-view state that hands the empty Reader's columns to the
        Items list -- never reads as a layout change that would deny an exact
        return across the list<->viewer transition.
        """
        canonical = resolve_media_reader_layout(
            int(self.size.width),
            self._media_state.reader_preferences,
        )
        pure_layout = resolve_media_reader_layout(
            canonical.reader_width,
            self._media_state.reader_preferences,
        )
        return (
            int(self.size.width),
            int(self.size.height),
            self._notes_state.compact,
            self._media_state.reader_preferences,
            pure_layout,
        )

    def _rail_switch_keeps_media_reader(self) -> bool:
        """Whether a rail press leaves the open Media Reader as it is.

        TASK-34000.25 (S-02): true for a SETTLED LOCAL item -- the viewer is
        the live view, no detail request is pending, the loaded identity is
        the selected one and local (``local:media:<id>``), and the detail it
        was composed from is still held. A server detail (reading progress
        is local-only, and the row has no Items entry to mark), a mid-load
        traversal and the list/Trash views all fall to the existing reset.
        A pure read of state: safe to ask on the way OUT of Media and on the
        way back IN, where the Reader is rebuilt from the retained detail.
        """
        session = self._media_state.reader_session
        loaded_id = session.loaded_id
        return (
            self._media_state.view == "viewer"
            and session.pending_request is None
            and not session.external_detail
            and loaded_id is not None
            and loaded_id.startswith("local:media:")
            and loaded_id == self._media_state.selected_media_id
            and isinstance(self._media_state.detail, Mapping)
        )

    def action_library_media_exit_review(self) -> None:
        """Exit review mode: deactivate the active set, keeping it resumable.

        task-28241 (AC3): distinct from Escape (which keeps the set active and
        just leaves the Reader). Only meaningful in the plain Reader with an
        active set; a no-op otherwise.
        """
        if not self._library_media_item_traversal_active():
            return
        service = self._review_set_service()
        if service is None:
            return
        # task-30042: surface a storage error instead of crashing the action.
        try:
            if service.get_active_review_set() is None:
                return
            service.deactivate_active()
        except Exception:
            logger.opt(exception=True).warning("review-set exit failed")
            self._notify_review_set(
                "Couldn't exit review — storage error.", severity="error"
            )
            return
        self._sync_library_media_viewer_or_recompose()

    def action_library_media_toggle_reviewed(self) -> None:
        """Toggle the current item's done mark in the active review set.

        task-28241 (AC2): the explicit counterpart to forward-advance's
        auto-mark -- lets a user un-mark a skimmed item, or mark the last one
        without advancing. A no-op outside a plain Reader with an active set
        whose cursor item is loaded.
        """
        if not self._library_media_item_traversal_active():
            return
        service = self._review_set_service()
        if service is None:
            return
        # task-30042: a storage error on an explicit mark gesture surfaces
        # instead of crashing the action or silently dropping the mark.
        try:
            self._toggle_reviewed_unguarded(service)
        except Exception:
            logger.opt(exception=True).warning("review-set toggle failed")
            self._notify_review_set(
                "Couldn't update the reviewed mark — storage error.",
                severity="error",
            )

    @on(Button.Pressed, "#library-media-review-dismiss-undo")
    def handle_library_media_review_dismiss_undo(self, event: Button.Pressed) -> None:
        """Restore the set named by the dismiss receipt (task-31236).

        Args:
            event: The receipt row's "Undo" press.
        """
        event.stop()
        receipt = self._media_state.review_dismiss_receipt
        # Qodo on #2366: one in-flight undo owns the receipt until it
        # settles -- a second press would CANCEL the first through the
        # exclusive worker group, and a racing receipt-close would strand
        # the restore without its receipt.
        if receipt is None or getattr(self, "_review_dismiss_undo_in_flight", False):
            return
        self._review_dismiss_undo_in_flight = True
        self.run_worker(
            self._review_dismiss_undo_worker(receipt),
            group="library_review_set",
            exclusive=True,
            exit_on_error=False,
        )

    @on(Button.Pressed, "#library-media-review-dismiss-receipt-close")
    def handle_library_media_review_dismiss_receipt_close(
        self, event: Button.Pressed
    ) -> None:
        """Clear the dismiss receipt without restoring anything.

        Args:
            event: The receipt row's "Dismiss" press.
        """
        event.stop()
        # Qodo on #2366: the receipt belongs to a pending undo until that
        # settles -- clearing it mid-restore left the restored set with no
        # visible acknowledgment.
        if getattr(self, "_review_dismiss_undo_in_flight", False):
            return
        self._media_state.review_dismiss_receipt = None
        _sync_library_canvas(self, "media")

    # -- TASK-36952.3.8 mover (1), byte-for-byte: ruling R3's shared sanitizer --
    @staticmethod
    def _sanitize_media_field(value: Any, *, max_length: int) -> str:
        """Sanitize a user-entered media field at the UI boundary.

        Runs the shared ``input_validation`` helpers before the value is
        handed to a persistence service (``update_media_item`` /
        ``create_highlight`` / ``save_analysis_version``), so over-long
        input is truncated and control characters are stripped, and any
        HTML/script markup that trips ``validate_text_input`` is neutralized
        -- keeping unsafe or oversized content from reaching storage. Normal
        text (including a lone ``<``/``>`` in prose) is returned unchanged.

        Args:
            value: The raw widget value to sanitize.
            max_length: Maximum length to allow before truncation.

        Returns:
            The sanitized field value.
        """
        text = sanitize_string(str(value or ""), max_length=max_length)
        if not validate_text_input(text, max_length=max_length, allow_html=False):
            # A dangerous HTML/script pattern was detected: break it up
            # (drop the angle brackets and inline handlers) but keep the
            # rest of the field rather than discarding user content.
            text = text.replace("<", "").replace(">", "")
            for pattern in ("javascript:", "onclick=", "onerror="):
                text = text.replace(pattern, "")
        return text


# --- BEGIN generated media-controller-state shims ---
# Permanent, not a cleanup-PR deletion target -- same reasoning as
# `LibraryPromptsController`'s own identical block: the byte-for-byte canon
# (recipe §1) forbids editing a moved body, so the attribute names those
# bodies already use have to keep resolving through *something*. Exposes
# every `LibraryMediaState` field under its original flat name via task 1's
# single-source `media_state_shim_attr()` -- TWO prefix families
# (`_library_media_` default, bare `_` for `selected_media_id`).
for _lmc_field in dataclasses.fields(LibraryMediaState):
    setattr(
        LibraryMediaController,
        media_state_shim_attr(_lmc_field.name),
        property(
            lambda self, _n=_lmc_field.name: getattr(
                self._media_state_accessor(), _n
            ),
            lambda self, value, _n=_lmc_field.name: setattr(
                self._media_state_accessor(), _n, value
            ),
        ),
    )
del _lmc_field
# --- END generated media-controller-state shims ---
