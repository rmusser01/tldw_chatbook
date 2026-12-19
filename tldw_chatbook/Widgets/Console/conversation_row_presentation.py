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
    # TASK-47868: keep a repeat's " (N)" visible; shorten the words before it.
    ordinal = CONSOLE_TITLE_ORDINAL_RE.search(collapsed)
    suffix = (
        ordinal.group() if ordinal and cell_len(collapsed) > available_cells else ""
    )
    if available_cells - cell_len(suffix) < 2:
        suffix = ""
    text = Text(collapsed[: len(collapsed) - len(suffix)])
    text.truncate(max(0, available_cells - cell_len(suffix)), overflow="ellipsis")
    return text.plain + suffix


def conversation_action_width(*, ascii_mode: bool) -> int:
    """Reserve the same target through every state change in a rendering mode.

    Args:
        ascii_mode: Whether ASCII indicator labels are being used.

    Returns:
        Fixed action-slot width in terminal cells.
    """
    return 9 if ascii_mode else 4
