"""Library names for the shared adaptive pane shell (Roleplay frame B0).

The retained three-role structure that lived here -- grip, shell and their
messages -- moved unchanged to ``tldw_chatbook.Widgets.adaptive_pane_shell``,
so a second destination (Roleplay) can share it without importing this
package. This module keeps every Library name working:

- The messages are the SAME objects (``LibraryPaneVisibilityChanged is
  PaneVisibilityChanged``). Every Library handler binds with ``@on(...)``,
  which matches on class identity, so nothing re-routes; a subclass alias
  would silently stop matching the shared shell's posts.
- The widgets are thin subclasses that supply only the Library's destination
  classes (``LIBRARY_ADAPTIVE_READER_CLASSES``) and painted names. They stay
  real classes because ``query(LibraryAdaptiveReaderPaneGrip)`` matches on the
  class NAME, and because Library code and tests construct them directly.
- Neither subclass defines ``on_mount``, ``on_resize`` or
  ``on_descendant_focus``: Textual dispatches those once per class in the MRO
  that defines one, so a redefinition here would run the shared body twice.
"""

from __future__ import annotations

from typing import Any, ClassVar, Mapping

from textual.widget import Widget

from tldw_chatbook.Utils.adaptive_reader_state import (
    PANE_GRIP_WIDTH,
    AdaptiveReaderEffectiveLayout,
    AdaptiveReaderLayoutPreferences,
    PaneName,
)
from tldw_chatbook.Widgets.adaptive_pane_shell import (
    ARROW_UPPER_POSITION_RATIO,
    AdaptivePaneClasses,
    AdaptivePaneGrip,
    AdaptivePaneShell,
    AdaptivePaneShellResized,
    PaneToggleRequested,
    PaneVisibilityChanged,
)

from tldw_chatbook.Widgets.workbench_focus import WorkbenchPaneTarget

__all__ = [
    "LIBRARY_ADAPTIVE_READER_CLASSES",
    "LIBRARY_ADAPTIVE_READER_GRIP_CLASS",
    "LIBRARY_ARROW_UPPER_POSITION_RATIO",
    "LIBRARY_PANE_GRIP_NAMES",
    "AdaptiveReaderShellResized",
    "LibraryAdaptiveReaderPaneGrip",
    "LibraryAdaptiveReaderShell",
    "LibraryPaneVisibilityChanged",
    "PaneToggleRequested",
    "resolve_adaptive_workbench_focus_targets",
    "resolve_library_workbench_focus_targets",
]

LIBRARY_ARROW_UPPER_POSITION_RATIO = ARROW_UPPER_POSITION_RATIO

#: The Library's destination classes (Roleplay frame B0). These are the class names the
#: Library always used, so ``css/features/_library.tcss`` matches them
#: unchanged, every token keeps the Library split prefix (the rules stay in the
#: lazy ``screen_agentic_library.tcss``), and boot CSS does not move.
LIBRARY_ADAPTIVE_READER_CLASSES = AdaptivePaneClasses(
    shell="library-adaptive-reader-shell",
    nav="library-adaptive-reader-library",
    items="library-adaptive-reader-items",
    work="library-adaptive-reader-work",
    grip="library-adaptive-reader-pane-grip",
)

#: Shared class every Library adaptive reader shell puts on BOTH of its pane
#: grips. Named here so focus code can recognise a grip without a magic string
#: (task-31567: the grips are the shell's first focusable widgets, so a
#: recompose hands them focus unless someone puts it back).
LIBRARY_ADAPTIVE_READER_GRIP_CLASS = LIBRARY_ADAPTIVE_READER_CLASSES.grip

#: (task-32355) What a grip PAINTS where its pane's spoken name would not fit
#: or would not be the name the guide uses. The Library pane's tooltip says
#: "Expand Library pane"; the handle itself is the "Nav" handle
#: (``Docs/User_Guide/library.md``), which is also the only form that reads in
#: a five-cell column.
LIBRARY_PANE_GRIP_NAMES = {"Library": "Nav"}

#: Same objects as the shared messages, never subclasses (module docstring).
AdaptiveReaderShellResized = AdaptivePaneShellResized
LibraryPaneVisibilityChanged = PaneVisibilityChanged


class LibraryAdaptiveReaderPaneGrip(AdaptivePaneGrip):
    """The Library's pane grip: the shared grip with the Library's class and names."""

    def __init__(
        self,
        pane: PaneName,
        *,
        open: bool,
        pane_label: str,
        extra_classes: str = "",
        width: int = PANE_GRIP_WIDTH,
        destination_class: str = LIBRARY_ADAPTIVE_READER_GRIP_CLASS,
        painted_names: Mapping[str, str] | None = LIBRARY_PANE_GRIP_NAMES,
        **kwargs: Any,
    ) -> None:
        """Build one Library grip; see ``AdaptivePaneGrip.__init__``.

        The two Library defaults are the only additions: the grip always
        carries ``LIBRARY_ADAPTIVE_READER_GRIP_CLASS`` (a bare grip built
        outside any shell still gets its ``:focus`` rule) and paints "Nav" for
        the Library pane.
        """
        super().__init__(
            pane,
            open=open,
            pane_label=pane_label,
            destination_class=destination_class,
            painted_names=painted_names,
            extra_classes=extra_classes,
            width=width,
            **kwargs,
        )


class LibraryAdaptiveReaderShell(AdaptivePaneShell):
    """The Library's adaptive reader shell: the shared shell, Library-keyed."""

    grip_type: ClassVar[type[AdaptivePaneGrip]] = LibraryAdaptiveReaderPaneGrip

    def __init__(
        self,
        library: Widget,
        items: Widget,
        work: Widget,
        layout: AdaptiveReaderEffectiveLayout,
        *,
        id_prefix: str,
        library_label: str,
        items_label: str,
        grip_classes: str = "",
        **kwargs: Any,
    ) -> None:
        """Assemble a Library shell; see ``AdaptivePaneShell.__init__``.

        Keeps the pre-B0 signature: every Library caller and subclass
        (``LibraryBrowseReaderShell``, ``LibraryArtifactsReaderShell``) builds
        it exactly as before.
        """
        super().__init__(
            library,
            items,
            work,
            layout,
            id_prefix=id_prefix,
            library_label=library_label,
            items_label=items_label,
            destination=LIBRARY_ADAPTIVE_READER_CLASSES,
            painted_names=LIBRARY_PANE_GRIP_NAMES,
            grip_classes=grip_classes,
            **kwargs,
        )


def resolve_adaptive_workbench_focus_targets(
    screen: Widget,
    base_targets: tuple[WorkbenchPaneTarget, ...],
    *,
    preferences: AdaptiveReaderLayoutPreferences | None = None,
    page_open: bool = False,
) -> tuple[WorkbenchPaneTarget, ...]:
    """Substitute viewport-collapsed grips into an adaptive reader's F6 cycle.

    TASK-45400.4 (LIB-04): mirrors ``LibraryArtifactsReaderShell.workbench_focus_targets``
    for all shared Library adaptive readers so ``F6`` / ``Shift+F6`` never stalls
    when a narrow viewport (80x24 / 100x30) auto-collapses the Library rail or
    Items pane, while still skipping panes the user explicitly collapsed via
    their grip at wider sizes.

    TASK-56843: with ``page_open`` the Work pane holds a page to come back to. While
    the list covers it, the list's grip stands in: closing the list shows the page.
    """
    if len(base_targets) < 2:
        return base_targets
    items_pane_id = base_targets[1].pane_id
    shell: LibraryAdaptiveReaderShell | None = None
    try:
        for candidate in screen.query(LibraryAdaptiveReaderShell):
            if (
                candidate.is_mounted
                and candidate.display
                and getattr(candidate.items, "id", None) == items_pane_id
            ):
                shell = candidate
                break
    except Exception:
        return base_targets
    if shell is None:
        return base_targets

    rail_target = base_targets[0]
    rail_auto_collapsed = preferences is None or bool(
        getattr(preferences, "library_open", True)
    )
    if (
        rail_auto_collapsed
        and not shell.library.display
        and shell.library_grip.display
        and shell.library_grip.id
    ):
        rail_target = WorkbenchPaneTarget(
            shell.library_grip.id, (shell.library_grip.id,)
        )
    items_target = base_targets[1]
    items_auto_collapsed = preferences is None or bool(
        getattr(preferences, "items_open", True)
    )
    if (
        items_auto_collapsed
        and not shell.items.display
        and shell.items_grip.display
        and shell.items_grip.id
    ):
        items_target = WorkbenchPaneTarget(
            shell.items_grip.id, (shell.items_grip.id,)
        )
    work_targets = base_targets[2:]
    if page_open and shell.items.display and not shell.work.display:
        work_targets = (
            WorkbenchPaneTarget(shell.items_grip.id, (shell.items_grip.id,)),
        )
    return (rail_target, items_target, *work_targets)


def resolve_library_workbench_focus_targets(
    screen: Any,
) -> tuple[WorkbenchPaneTarget, ...]:
    """Return the active Library destination's global F6/Shift+F6 focus targets."""
    from tldw_chatbook.Library.library_shell_state import (
        LIBRARY_ROW_BROWSE_COLLECTIONS,
        LIBRARY_ROW_BROWSE_CONVERSATIONS,
        LIBRARY_ROW_BROWSE_MEDIA,
        LIBRARY_ROW_BROWSE_NOTES,
        LIBRARY_ROW_BROWSE_PROMPTS,
        LIBRARY_ROW_BROWSE_SKILLS,
        LIBRARY_ROW_CREATE_NOTE,
        LIBRARY_ROW_CREATE_PROMPT,
        LIBRARY_ROW_CREATE_SKILL,
    )
    from tldw_chatbook.UI.Library_Modules.screen_constants import (
        LIBRARY_NOTES_FULL_CANVAS_VIEWS,
    )

    row_id = screen._library_selected_row_id
    if row_id.startswith("artifacts-"):
        controller = screen._artifacts_controller
        if controller is not None and controller.shell is not None:
            return controller.shell.workbench_focus_targets()
    file_notes_active = (
        callable(getattr(screen, "_file_notes_active", None))
        and screen._file_notes_active()
    )
    notes_prefs = (
        getattr(getattr(screen, "_notes_state", None), "file_notes_reader_preferences", None)
        if file_notes_active
        else getattr(getattr(screen, "_notes_state", None), "reader_preferences", None)
    )
    notes_targets = (
        (
            screen._NOTES_WORKBENCH_FOCUS_TARGETS[0],
            WorkbenchPaneTarget(
                "file-notes-navigator",
                ("file-notes-tree", "file-notes-search"),
            ),
            *screen._NOTES_WORKBENCH_FOCUS_TARGETS[2:],
        )
        if file_notes_active and len(screen._NOTES_WORKBENCH_FOCUS_TARGETS) >= 2
        else screen._NOTES_WORKBENCH_FOCUS_TARGETS
    )
    adaptive_map = {
        LIBRARY_ROW_BROWSE_MEDIA: (
            screen._MEDIA_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_media_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_BROWSE_COLLECTIONS: (
            screen._COLLECTIONS_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_collections_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_BROWSE_CONVERSATIONS: (
            screen._CONVERSATION_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_conversations_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_BROWSE_NOTES: (notes_targets, notes_prefs),
        LIBRARY_ROW_CREATE_NOTE: (notes_targets, notes_prefs),
        LIBRARY_ROW_BROWSE_PROMPTS: (
            screen._PROMPTS_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_prompts_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_CREATE_PROMPT: (
            screen._PROMPTS_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_prompts_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_BROWSE_SKILLS: (
            screen._SKILLS_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_skills_state", None), "reader_preferences", None),
        ),
        LIBRARY_ROW_CREATE_SKILL: (
            screen._SKILLS_WORKBENCH_FOCUS_TARGETS,
            getattr(getattr(screen, "_skills_state", None), "reader_preferences", None),
        ),
    }
    entry = adaptive_map.get(row_id)
    if entry is not None:
        base, prefs = entry
        notes_view = getattr(getattr(screen, "_notes_state", None), "view", None)
        return resolve_adaptive_workbench_focus_targets(
            screen,
            base,
            preferences=prefs,
            page_open=base is screen._NOTES_WORKBENCH_FOCUS_TARGETS
            and notes_view in LIBRARY_NOTES_FULL_CANVAS_VIEWS,
        )
    return screen._WORKBENCH_FOCUS_TARGETS
