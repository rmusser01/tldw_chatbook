"""Cell-safe layout shared by flat conversations and workspace rows."""

from rich.cells import cell_len
from rich.text import Text

from tldw_chatbook.Chat.console_chat_models import CONSOLE_TITLE_ORDINAL_RE


def conversation_title_cells(title: str, available_cells: int) -> str:
    """Return one physical title line within the exact available cell budget.

    Args:
        title: Raw conversation title; whitespace is collapsed.
        available_cells: Maximum terminal cells, including any ellipsis.

    Returns:
        A cell-safe title, or an empty string for a nonpositive budget.
    """
    if available_cells <= 0:
        return ""
    collapsed = " ".join(str(title).split())
    # TASK-47868: keep a repeat's " (N)" visible; shorten the words before it,
    # down to the bare "(N)" when the row has room for nothing else.
    ordinal = CONSOLE_TITLE_ORDINAL_RE.search(collapsed)
    shown = ordinal.group() if ordinal and cell_len(collapsed) > available_cells else ""
    suffix = shown if available_cells - cell_len(shown) >= 2 else shown.lstrip()
    if cell_len(suffix) > available_cells:
        suffix = shown = ""
    budget = available_cells - cell_len(suffix)
    text = Text(collapsed[: len(collapsed) - len(shown)])
    text.truncate(budget, overflow="ellipsis")  # truncate(0) keeps it all
    return (text.plain if budget > 0 else "") + suffix


def conversation_action_width(*, ascii_mode: bool) -> int:
    """Reserve the same target through every state change in a rendering mode.

    Args:
        ascii_mode: Whether ASCII indicator labels are being used.

    Returns:
        Fixed action-slot width in terminal cells.
    """
    return 9 if ascii_mode else 4
