"""Layout economy for the Console transcript's widgets (TASK-46537).

One layout request from any widget lays out the whole screen, and that pass
costs more with every mounted turn. The mixins here keep a transcript widget
from asking when the answer is already known:

- ``TranscriptSettledSizeMixin``: recording a laid-out size asks for no second
  pass. It overrides a private Textual hook, checked at import.
- ``ConsoleStreamedParagraphMixin``: a streamed paragraph asks for a layout
  only when its wrapped height changes. Public Textual API only.
"""

from __future__ import annotations

import inspect

from loguru import logger
from textual.geometry import Size
from textual.visual import VisualType
from textual.widget import Widget
from textual.widgets import Markdown, Static

#: The parameters of Textual's private ``Widget._size_updated``, as overridden
#: below. ``Screen`` passes the first three by position and ``layout`` by name.
_SIZE_HOOK_PARAMETERS = ("self", "size", "virtual_size", "container_size", "layout")


def textual_size_hook_is_compatible(widget_type: type = Widget) -> bool:
    """Whether Textual's private size hook has the shape overridden here.

    ``Widget._size_updated`` is not public API. Textual's own ``ScrollView``
    overrides it with this signature and ``Screen`` calls it with
    ``layout=False`` on its scroll path, but an upgrade can still change it.

    Args:
        widget_type: The class whose hook is inspected. Tests pass a stand-in.

    Returns:
        True when the hook exists with exactly the overridden parameters.
        False leaves every transcript widget on Textual's own behaviour, one
        more layout pass per resize, instead of failing at the first layout.
    """
    hook = getattr(widget_type, "_size_updated", None)
    if not callable(hook):
        return False
    try:
        parameters = inspect.signature(hook).parameters
    except (TypeError, ValueError):
        return False
    return tuple(parameters) == _SIZE_HOOK_PARAMETERS


_SIZE_HOOK_COMPATIBLE = textual_size_hook_is_compatible()
if not _SIZE_HOOK_COMPATIBLE:
    logger.warning(
        "Textual's Widget._size_updated changed shape; Console transcript "
        "widgets keep Textual's second layout pass after a resize"
    )


class TranscriptSettledSizeMixin:
    """Record a laid-out size without asking for a second whole-screen layout.

    Textual stores a widget's new size by assigning ``virtual_size``, a
    reactive declared ``layout=True``, so every layout pass that changes a
    size asks for one more whole-screen pass, which finds nothing to move
    (47 of a streamed reply's 154 passes). With ``layout=False`` Textual
    stores the same sizes and still updates the scrollbars
    (``_scroll_update``); it leaves out that request, and it does not run
    watchers on ``virtual_size``. A class using this mixin must therefore
    not watch its own ``virtual_size``: the watcher would never fire on a
    layout.

    The rule is the one transcript rows have had since b5116d4690: with both
    overflows hidden there is no scrollbar that could appear, so nothing
    hangs on the new size. A scrolling widget opts in through
    ``SettledScrollSizeMixin``.
    """

    #: Set on a scrolling widget whose scrollbar changes ask for their own layout.
    settles_size_when_scrolling = False

    def _size_echo_is_redundant(self) -> bool:
        """Whether a layout asked for by the new size would repeat this one."""
        if self.settles_size_when_scrolling:
            return True
        styles = self.styles
        return styles.overflow_x == styles.overflow_y == "hidden"

    if _SIZE_HOOK_COMPATIBLE:

        def _size_updated(
            self,
            size: Size,
            virtual_size: Size,
            container_size: Size,
            layout: bool = True,
        ) -> bool:
            # Native layout has already placed this widget and its children.
            if layout and self._size_echo_is_redundant():
                layout = False
            return super()._size_updated(size, virtual_size, container_size, layout)


class SettledScrollSizeMixin(TranscriptSettledSizeMixin):
    """The same for a widget that scrolls: the Console transcript itself.

    The hidden-overflow rule does not cover a scrolling widget. Its new
    virtual size still needs no layout of its own: Textual updates the
    scrollbar in the same call, and a scrollbar that appears or goes asks for
    a layout itself (``show_vertical_scrollbar`` is a ``layout=True``
    reactive, and the scrollbar's ``display`` changes).
    """

    settles_size_when_scrolling = True


class ConsoleStreamedParagraphMixin(TranscriptSettledSizeMixin):
    """Repaint a streamed paragraph in place while its height is unchanged.

    ``Markdown.append`` re-writes the last paragraph on every streamed update
    through ``Static.update``, whose default asks for a layout. Measured at
    20 words a second: 100 requests per reply for 47 changes of height.
    """

    def update(self, content: VisualType = "", *, layout: bool = True) -> None:
        """Update the paragraph, laying out only when its height changes.

        Args:
            content: New content, as for ``Static.update``.
            layout: Whether the caller wants a layout; ``False`` is kept.
        """
        if layout and self._wraps_to_laid_out_height(content):
            layout = False
        super().update(content, layout=layout)

    def _wraps_to_laid_out_height(self, content: object) -> bool:
        """Whether ``content`` fills exactly the lines this block already has.

        It asks what the layout would ask, ``Visual.get_height`` with this
        block's styles at the content width of the last layout, and compares
        the answer with the content height of the last layout. Anything it
        cannot establish (not attached, never laid out, an auto width that
        the text itself sets, content that is not a Visual) answers False,
        which is Textual's ordinary path. A resize or a style change in
        flight lays out on its own, with the new content.

        Args:
            content: The content about to be shown.

        Returns:
            True when showing ``content`` cannot change this block's size.
        """
        get_height = getattr(content, "get_height", None)
        if not callable(get_height) or not self.is_attached:
            return False
        styles = self.styles
        if styles.is_auto_width:
            return False
        # ``outer_size`` is the size the last layout recorded; unlike
        # ``content_size`` it does not read the compositor's map.
        outer_width, outer_height = self.outer_size
        gutter = styles.gutter
        width = outer_width - gutter.width
        height = outer_height - gutter.height
        if width <= 0 or height <= 0:
            return False
        return get_height(styles, width) == height


def block_bases(flavor_mixin: type, block_type: type[Widget]) -> tuple[type, ...]:
    """Bases for one Console subtype of a Textual Markdown block.

    Only a paragraph is re-written in place while it streams; Textual replaces
    every other block on an append, so only the paragraph gets the mixin.

    Args:
        flavor_mixin: The Console mixin every such subtype starts with.
        block_type: Textual's own block class.

    Returns:
        The bases, ``block_type`` last.
    """
    paragraph = getattr(Markdown, "BLOCKS", {}).get("paragraph_open")
    if (
        isinstance(paragraph, type)
        and issubclass(block_type, paragraph)
        and issubclass(block_type, Static)
    ):
        return (flavor_mixin, ConsoleStreamedParagraphMixin, block_type)
    return (flavor_mixin, block_type)
