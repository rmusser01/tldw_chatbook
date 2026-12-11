"""Editor view composition owned by the Library Notes canvas."""

from __future__ import annotations

from .library_notes_canvas import (
    Any,
    Button,
    ComposeResult,
    Horizontal,
    LibraryNotesCanvas,
    Markdown,
    NOTES_AUTHORITY_PREFIX,
    NoMatches,
    NoteEditorInput,
    NoteEditorTextArea,
    NotesStatusChannels,
    Static,
    Vertical,
    VerticalScroll,
    _HEADER_MODE_LABELS,
    _HEADER_TASK_LABELS,
    _NOTE_FIELD_INVALID_CLASS,
    _header_shape,
    _library_note_back_label,
    _library_note_field_hint,
    _library_note_heading_title,
    _pending_widget_lookup,
    ellipsize_note_title_cells,
    escape_markup,
    library_note_backlink_header,
    library_note_chrome_facts,
    library_note_location_line,
    library_note_property_block,
    native_note_source_is_exact,
    render_preview_source,
)
from tldw_chatbook.Widgets.document_diagnostics import DocumentDiagnostics


def compose_note_editor(self: LibraryNotesCanvas) -> ComposeResult:
    """Mount every editor-session presentation surface exactly once.

    TASK-34000.25 (review finding S-02's false "changed elsewhere" and
    its siblings -- Edit, Preview and Info stacked, two Back buttons, the
    bulk strip, the body unpainted): every display-gated surface is
    gated from ``presentation_state`` HERE, through the same helper
    ``apply_session_state`` runs, before any of it mounts. The mount-time
    apply never ran (Textual sets ``is_mounted`` after the Mount
    handler), and every later sync was a race the retained-note return
    did not always win. ``roots`` holds the top-level nodes so the whole
    pending tree can be gated on the last line, where it is complete and
    still unmounted (``_pending_widget_lookup``).
    """
    presentation_state = self.presentation_state
    if presentation_state is None:
        return
    roots: list[Any] = []

    def root(widget: Any) -> Any:
        roots.append(widget)
        return widget

    snapshot = presentation_state.snapshot
    title = snapshot.title
    content = snapshot.body
    keywords_text = snapshot.keywords_text
    metadata_line = presentation_state.metadata_line
    status_line = presentation_state.status_line
    channels = presentation_state.status_channels or NotesStatusChannels(
        status_line or "Saved",
        NOTES_AUTHORITY_PREFIX,
    )

    # File-synced notes may carry YAML front matter; consume it instead
    # of rendering the delimiter block as note content.
    from tldw_chatbook.Utils.markdown_parsing import front_matter_parser_factory

    # task-32139: Edit/Preview said "‹ Notes", Info said "‹ Note" (two
    # wordings for the identical Back action, live-caught at 235x52),
    # and BOTH said "‹ Notes" on a compact terminal where the guide
    # documents "‹ Back to list" (60x24). One label now, sized by
    # ``self.compact`` like the guide's own compact-vs-wide split.
    back_label = _library_note_back_label(self.compact)
    # task-32548: the heading strip carries the same tie-break the note's
    # list row carries, so two same-titled notes stay distinguishable once
    # one of them is open. Appended AFTER the ellipsis so a long title
    # cannot eat the identity.
    heading_title = _library_note_heading_title(
        title, presentation_state.title_suffix, 72
    )
    with root(Horizontal(id="library-note-heading")):
        yield Button(
            back_label,
            id="library-note-back",
            classes="library-canvas-action",
            compact=True,
        )
        yield Button(
            back_label,
            id="library-note-context-back",
            classes="library-canvas-action",
            compact=True,
        )
        if presentation_state.link_origin is not None:
            # TASK-34000.28 (N-21): one hop back to the note a followed
            # backlink or note link came from.
            yield Button(
                self._link_back_label(),
                id="library-note-link-back",
                classes="library-canvas-action",
                compact=True,
                tooltip=escape_markup(f"Back to {presentation_state.link_origin[1]}"),
            )
        yield Static(
            heading_title,
            id="library-note-editor-title",
            markup=False,
        )
        yield Static(
            heading_title,
            id="library-note-preview-title",
            markup=False,
        )
        yield Static(
            heading_title,
            id="library-note-context-title",
            markup=False,
        )
        yield Static(
            channels.authority_git,
            id="library-note-authority-git-status",
            markup=False,
        )
    # task-32640: one row under the title saying which of the three
    # worlds this note is in, and -- for a note kept in step with a file
    # -- which file, and when that file was last written. Composed
    # unconditionally so the answer is on screen in Edit, Preview and
    # Info alike; `_note_location_follows_width` re-states it against the
    # pane's measured width, like the chrome strip below the body.
    yield root(
        Static(
            library_note_location_line(
                presentation_state.location_path,
                presentation_state.location_written,
                self._effective_pane_width(),
                attention=presentation_state.location_attention,
            ),
            id="library-note-location",
            markup=False,
        )
    )
    yield root(
        Static(
            "Included in bulk selection"
            if presentation_state.bulk_included
            else "Not included in bulk selection",
            id="library-note-bulk-status",
            classes="destination-purpose",
            markup=False,
        )
    )
    with root(Horizontal(id="library-note-header-second-row")):
        yield Static(
            channels.content_recovery,
            id="library-note-status",
            markup=False,
        )
        primary_actions = Horizontal(
            id="library-note-primary-actions", classes="ds-toolbar"
        )
        primary_actions.add_class("h-auto")
        edit_label, preview_label, info_label = _HEADER_MODE_LABELS
        save_label, use_in_console_label, _discard_label = _HEADER_TASK_LABELS
        with primary_actions:
            with Horizontal(id="library-note-mode-controls", classes="ds-toolbar"):
                yield Button(
                    edit_label,
                    id="library-note-edit",
                    classes="library-canvas-action",
                    compact=True,
                )
                yield Button(
                    preview_label,
                    id="library-note-preview",
                    classes="library-canvas-action",
                    compact=True,
                )
                yield Button(
                    info_label,
                    id="library-note-context",
                    classes="library-canvas-action",
                    compact=True,
                )
            with Horizontal(id="library-note-task-actions", classes="ds-toolbar"):
                yield Button(
                    save_label,
                    id="library-note-save",
                    classes="library-canvas-action",
                    compact=True,
                )
                yield Button(
                    use_in_console_label,
                    id="library-note-use-in-console",
                    classes="library-canvas-action",
                    compact=True,
                )
                work_width = self._effective_work_width()
                discard_new = Button(
                    self._discard_new_label(
                        self.compact,
                        _header_shape(work_width, self.compact),
                        work_width,
                    ),
                    id="library-note-discard-new",
                    classes="library-canvas-action library-media-action-danger",
                    compact=True,
                )
                # TASK-34000.8: hidden by VISIBILITY, never by display.
                # An invisible Button keeps its cells, so the task row
                # is always its Discard-shown width and the mode
                # controls beside it never move when Discard comes and
                # goes (TASK-32623's guarantee, by construction, in
                # place of the 61-cell `min-width` that pushed Save off
                # a 48-cell pane). Textual 8.2.8 leaves an invisible
                # node out of `focus_chain` and `get_widget_at`, so it
                # is neither Tab-reachable nor clickable. Its visibility
                # and disabled state are gates, set by
                # ``_apply_editor_surface_gates`` on the last line of
                # this compose like every other (fix round 2).
                yield discard_new
    # TASK-34000.10 (N-07): a veto standing when the editor composes is
    # marked here, from the state, for the same reason every other
    # display-gated surface is (the mount-time apply never runs).
    vetoed_field = presentation_state.validation_field
    veto_reason = presentation_state.validation_message
    with root(VerticalScroll(id="library-note-editor-region", can_focus=False)):
        with Horizontal(id="library-note-title-row"):
            yield Static("Title", id="library-note-title-label", markup=False)
            title_input = NoteEditorInput(
                value="" if self.title_placeholder_only else title,
                placeholder="Untitled" if self.title_placeholder_only else "",
                id="library-note-title",
            )
            title_input.set_class(vetoed_field == "title", _NOTE_FIELD_INVALID_CLASS)
            yield title_input
        yield _library_note_field_hint(
            "library-note-title-hint", vetoed_field == "title", veto_reason
        )
        # task-32642 AC#3: keywords used to be reachable only by opening
        # Info -- this Input is the twin that lived, permanently
        # undisplayed, inside `#library-note-wide-utilities`. It is the
        # same id, the same `Input.Changed` handler and the same
        # `apply_session_state` reconciliation it always had; only its
        # parent changed, so it is now on the editor's own Tab ring,
        # under the title, where the note's other two fields are.
        with Horizontal(id="library-note-keywords-row"):
            yield Static("Keywords", id="library-note-keywords-label", markup=False)
            keywords_input = NoteEditorInput(
                value=keywords_text,
                placeholder="Comma-separated keywords",
                id="library-note-keywords",
            )
            keywords_input.set_class(
                vetoed_field == "keywords", _NOTE_FIELD_INVALID_CLASS
            )
            yield keywords_input
        yield _library_note_field_hint(
            "library-note-keywords-hint", vetoed_field == "keywords", veto_reason
        )
        yield DocumentDiagnostics(id="library-note-document-tools")
        yield Static("Body", id="library-note-body-label", markup=False)
        body_area = NoteEditorTextArea(content, id="library-note-body")
        body_area.set_class(vetoed_field == "body", _NOTE_FIELD_INVALID_CLASS)
        yield body_area
        yield _library_note_field_hint(
            "library-note-body-hint", vetoed_field == "body", veto_reason
        )
        with VerticalScroll(id="library-note-exact-source-region", can_focus=True):
            yield Static(content, id="library-note-exact-source", markup=False)

    with root(VerticalScroll(id="library-note-preview-region", can_focus=True)):
        # task-32142 AC#1: the shared heading row's title Static (above)
        # sits in a crowded strip with the mode buttons and Back --
        # easy to miss, and NOT part of the scrolling content, so it
        # never reads as the document's own title the way Edit's Title
        # field does. This one renders INSIDE the preview, immediately
        # above the rendered body, like a document heading.
        yield Static(
            ellipsize_note_title_cells(title, 72),
            id="library-note-preview-body-title",
            classes="destination-section",
            markup=False,
        )
        # TASK-34000.11 (AC#3): ``open_links=False`` -- Textual's default
        # hands every clicked href to ``app.open_url``, which sent a
        # ``note://<id>`` to the operating system. The screen handles
        # ``Markdown.LinkClicked`` for this body instead (a note link
        # opens the note; http(s) goes to the browser through the app's
        # own worker; anything else is refused with a notice).
        yield Markdown(
            (
                render_preview_source(content, title=title)
                if native_note_source_is_exact(content)
                and snapshot.draft.content_language in (None, "markdown")
                else ""
            ),
            id="library-note-preview-body",
            parser_factory=front_matter_parser_factory(),
            open_links=False,
        )
        yield Static(content, id="library-note-source-preview", markup=False)
    # TASK-34000.11 (AC#1): the ``[[`` picker. Its own root, not a child
    # of ``#library-note-editor-region``: that region is hidden while
    # Preview shows, and the Preview's Enter lists several links through
    # this same overlay (follow mode). Hidden in code until the
    # controller shows it. Imported here, not at module level
    # (ADR-097): the screen pre-import pass loads this canvas, and the
    # picker is first needed when an editor composes.
    from tldw_chatbook.Widgets.Library.library_note_link_picker import (
        LibraryNoteLinkPicker,
    )

    yield root(
        LibraryNoteLinkPicker(
            id="library-note-link-picker", classes="library-note-link-picker"
        )
    )
    with root(VerticalScroll(id="library-note-context-region", can_focus=True)):
        yield Static("Properties", classes="destination-section", markup=False)
        with Horizontal(id="library-note-context-keywords-row"):
            yield Static(
                "Keywords", id="library-note-context-keywords-label", markup=False
            )
            context_keywords_input = NoteEditorInput(
                value=keywords_text,
                placeholder="Comma-separated keywords",
                id="library-note-context-keywords",
            )
            context_keywords_input.set_class(
                vetoed_field == "keywords", _NOTE_FIELD_INVALID_CLASS
            )
            yield context_keywords_input
        yield _library_note_field_hint(
            "library-note-context-keywords-hint",
            vetoed_field == "keywords",
            veto_reason,
        )
        yield Static(
            library_note_property_block(
                presentation_state.properties,
                metadata_line,
                compact=self.compact,
            ),
            id="library-note-context-meta",
            markup=False,
        )
        backlinks = (
            presentation_state.backlinks if presentation_state is not None else ()
        )
        self._rendered_backlinks = tuple(backlinks)
        yield Static(
            library_note_backlink_header(
                self._rendered_backlinks,
                presentation_state.backlinks_status
                if presentation_state is not None
                else "loading",
            ),
            id="library-note-context-backlinks-title",
            markup=False,
        )
        backlink_rows = Vertical(id="library-note-context-backlinks")
        # Auto height or the empty container claims the whole Info
        # scroll region and pushes Reuse & Export off the pane.
        backlink_rows.add_class("h-auto")
        with backlink_rows:
            yield from self._backlink_buttons(self._rendered_backlinks)
        yield Static("Reuse & Export", classes="destination-section", markup=False)
        legacy_use_in_console = Button(
            "Use in Console",
            id="library-note-context-use-in-console",
            classes="library-canvas-action",
            compact=True,
        )
        # Retain the incumbent selector/handler for compatibility while the
        # single visible affordance lives in the primary task group.
        legacy_use_in_console.display = False
        yield legacy_use_in_console
        yield Button(
            "Copy",
            id="library-note-context-copy",
            classes="library-canvas-action",
            compact=True,
        )
        yield Button(
            "Download source",
            id="library-note-context-export-source",
            classes="library-canvas-action",
            compact=True,
        )
        yield Button(
            "Export note",
            id="library-note-context-export-portable",
            classes="library-canvas-action",
            compact=True,
        )
        yield Button(
            "Export Markdown",
            id="library-note-context-export-md",
            classes="library-canvas-action",
            compact=True,
        )
        yield Button(
            "Export text",
            id="library-note-context-export-txt",
            classes="library-canvas-action",
            compact=True,
        )
        yield Static(
            presentation_state.transfer_status
            if presentation_state is not None
            else "",
            id="library-note-context-transfer-status",
            markup=False,
        )
        yield Static("Danger", classes="destination-section", markup=False)
        yield Button(
            "Delete",
            id="library-note-context-delete",
            classes="library-canvas-action library-media-action-danger",
            compact=True,
        )
        # task-32268: the prompt belongs to the button above it. It used
        # to compose as a sibling of every region, below the (hidden)
        # wide utilities and the conflict callout -- live at dev
        # 4a14b3f36f it painted five rows under Delete and OUTSIDE the
        # Info border, which closed above it, so the guide's "renders
        # where Delete was pressed" was not what the screen showed. It is
        # the next child of Danger now, which is also the only place it
        # can be: Delete is reachable from Info alone (task-32132), and
        # ``apply_session_state`` keeps Info open while confirming.
        yield from self._compose_delete_confirmation()
    # task-32143: the editor chrome strip. One row at the bottom of the
    # body, where a terminal reader looks for a status line, carrying
    # the two facts the critique found nowhere on the editing surface:
    # the word count (it lived only under Info) and the caret's line and
    # column (it existed nowhere at all).
    #
    # It does NOT carry the save state, even though the design sketch
    # asked for it: ``apply_compact_presentation`` sets the save state's
    # width/height/wrap as INLINE styles that assume it sits in
    # ``#library-note-header-second-row`` (whose own ``min_height`` is
    # pinned to 3 there), so relocating it means rewriting that shared
    # compact block and re-pinning five deliberate tests -- see
    # task-32143's Implementation Notes.
    yield root(
        Static(
            library_note_chrome_facts(0, 0, 0),
            id="library-note-chrome-facts",
            markup=False,
        )
    )
    yield root(
        Static(
            presentation_state.transfer_status,
            id="library-note-transfer-status",
            markup=False,
        )
    )

    wide_utilities = root(Vertical(id="library-note-wide-utilities"))
    with wide_utilities:
        # task-32642 AC#3: the Keywords label and field that used to sit
        # here are now in `#library-note-editor-region`, displayed. This
        # container stays `display = False` and keeps only the duplicate
        # action buttons it always had.
        # task-32143 AC#2: `#library-note-meta` used to render the
        # Created/Modified/version/word-count line here. Its container
        # has been `display = False` unconditionally since the utilities
        # moved into Info (see ``apply_session_state``), so it was
        # composed and re-rendered on every state apply and never seen.
        # Info's `#library-note-context-meta` is the one that is read,
        # and the word count it carried now also reads on the chrome
        # strip under the body. Removed rather than left as a second,
        # invisible home for the same sentence.
        wide_actions = Horizontal(classes="ds-toolbar")
        wide_actions.add_class("h-auto")
        with wide_actions:
            yield Button(
                "Download source",
                id="library-note-export-source",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Export note",
                id="library-note-export-portable",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Export Markdown",
                id="library-note-export-md",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Export text",
                id="library-note-export-txt",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Copy",
                id="library-note-copy",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Delete",
                id="library-note-delete",
                classes="library-canvas-action library-media-action-danger",
                compact=True,
            )

    conflict_region = root(Vertical(id="library-note-conflict-region"))
    with conflict_region:
        yield Static(
            "This note changed elsewhere — Overwrite saves your text; "
            "Reload discards it.",
            id="library-note-conflict-copy",
            classes="destination-purpose",
            markup=False,
        )
        conflict_actions = Horizontal(
            id="library-note-conflict-actions", classes="ds-toolbar"
        )
        conflict_actions.add_class("h-auto")
        with conflict_actions:
            yield Button(
                "Overwrite",
                id="library-note-conflict-overwrite",
                classes="library-canvas-action",
                compact=True,
            )
            yield Button(
                "Reload",
                id="library-note-conflict-reload",
                classes="library-canvas-action",
                compact=True,
            )
    # Every root above is composed and still unmounted: gate the whole
    # tree from the state now, before the first frame can paint it.
    try:
        self._apply_editor_surface_gates(
            presentation_state, _pending_widget_lookup(roots)
        )
    except NoMatches as exc:
        self._defer_editor_surface_gates(exc)
