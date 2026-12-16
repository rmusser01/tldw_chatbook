"""ASCII-safe glyph fallback mode for narrow-font terminals (AC-01, TASK-2154.19).

Some terminals render the Console glyph vocabulary poorly: "◌" (U+25CC) is
commonly missing or narrow, geometric shapes are font-dependent, and emoji
paint double-width or not at all. This module owns the opt-in escape hatch:
when ``appearance.ascii_glyphs`` is enabled, every status marker resolves to
a pure-ASCII substitute via ``resolve_glyph`` / ``resolve_glyph_text``.
A second table, ``FRAME_GLYPH_FALLBACKS`` (the Roleplay frame's punctuation),
is consulted by ``resolve_glyph`` only; ``resolve_glyph_text`` uses
``ASCII_GLYPH_FALLBACKS`` alone, because its callers pass user text.

Deliberately a zero-import leaf: ``Widgets.destination_rail`` must stay free
of the Chat layer (ADR-034) and ``Workspaces.conversation_browser_state``
threads glyph strings without model imports, so the fallback machinery lives
here, below both. ``Chat.console_glyphs`` documents the vocabulary; this
module decides how it renders.

Both maps are keyed by CHARACTER, not by constant, so every consumer of the
same glyph gets the same substitute no matter which import path it took.
Substitutes are bracketed where the marker carries meaning (state, urgency)
and bare punctuation where it is a pure geometric affordance (disclosure
triangles, the draft caret) -- a lone ``x`` on a button reads "close", while
``[x]`` in a tab label reads "done".
"""

from __future__ import annotations

#: Character -> ASCII substitute, applied only while ASCII mode is on.
#: Keep in sync with the status-marker vocabulary in
#: ``Chat/console_glyphs.py``, ``Chat/console_chat_models.py``
#: (``CONSOLE_RUN_MARKER_GLYPHS``), and ``Widgets/destination_rail.py``;
#: ``Tests/Chat/test_console_glyphs.py`` pins the completeness of this map.
ASCII_GLYPH_FALLBACKS: dict[str, str] = {
    "⚓": "H",  # hook permissions
    # Run markers (console_chat_models.CONSOLE_RUN_MARKER_GLYPHS) + the
    # shared in-progress/done vocabulary (console_glyphs). The urgency order
    # lives in Workspaces/conversation_browser_state._RUN_MARKER_URGENCY,
    # which mirrors these keys as literals.
    "●": "[*]",  # agent running / in progress
    "◆": "[!]",  # waiting for approval
    "⚠": "[!]",  # stuck/blocked (STATUS_GLYPHS) -- same attention mark
    "✗": "[X]",  # failed
    "✓": "[x]",  # finished ok / done; marked (Roleplay items list, frame slice B2a)
    "◈": "[s]",  # background sub-agent ended -- unseen (PR3a-2 Task 4)
    # Session + voice lifecycle (console_glyphs).
    "◌": "[~]",  # temporary session
    "◉": "(rec)",  # voice capture live
    "◐": "(~)",  # voice pipeline working
    "✕": "x",  # close/clear buttons
    # Geometric affordances: disclosure, direction, and status shapes.
    "▸": ">",  # collapsed / active / collapse-right
    "◂": "<",  # collapse-left
    "▾": "v",  # expanded
    "▼": "v",  # overflow / more below
    "▴": "^",  # expand-up toggle
    "◀": "<",  # scroll-left arrow
    "▶": ">",  # scroll-right arrow
    "■": "#",  # stop square
    "▲": "^",  # deck/up triangle
    "▢": "+",  # unset conversation-appearance slot (task-31207)
    # RAG scope source types.
    "▦": "[M]",  # media
    "✎": "[N]",  # note
    # Composer furniture.
    "▌": "|",  # draft caret
    "📎": "[+]",  # staged attachment indicator
    "📋": "[P]",  # prompt / paste marker
    "📄": "[F]",  # inserted / staged file marker
}

#: Roleplay frame vocabulary (spec section 4.12; frame slice B1). Resolved
#: glyph-by-glyph through ``resolve_glyph`` ONLY. Deliberately not part of
#: ``ASCII_GLYPH_FALLBACKS``: ``resolve_glyph_text`` rewrites every character
#: of Console user text (staged file names, Inspect rows), and these are
#: ordinary punctuation users type (owner decision 2026-10-09, TASK-33910.2).
FRAME_GLYPH_FALLBACKS: dict[str, str] = {
    # Breadcrumb and return arrows, the truncation ellipsis, separators, the
    # indent key and arrow-key names, and the multiplication sign ("✕" in
    # ASCII_GLYPH_FALLBACKS is the close glyph, a different character).
    "›": ">",  # breadcrumb / "go there" (Settings ›)
    "‹": "<",  # return crumb (‹ Library)
    "…": "...",  # truncation ellipsis
    "·": "-",  # inline separator
    "—": "-",  # em dash in copy
    "⇥": ">|",  # tab key
    "→": "->",  # right arrow key
    "←": "<-",  # left arrow key
    "↑": "^",  # up arrow key
    "↓": "v",  # down arrow key
    "×": "x",  # multiplication sign
}

_ASCII_MODE = False


def set_ascii_glyph_mode(enabled: bool) -> None:
    """Enable or disable ASCII-safe glyph substitution process-wide.

    Called once at app compose from ``appearance.ascii_glyphs`` and live by
    the Settings > Appearance toggle; widgets painted before a flip keep
    their current glyphs until their next sync/render.

    Args:
        enabled: True to map every known marker to its ASCII substitute,
            False to render the unicode glyph vocabulary as-is.
    """
    global _ASCII_MODE
    _ASCII_MODE = bool(enabled)


def ascii_glyph_mode() -> bool:
    """Return whether ASCII-safe glyph substitution is active.

    Returns:
        True while ASCII mode is on, False otherwise.
    """
    return _ASCII_MODE


def resolve_glyph(glyph: str) -> str:
    """Return the ASCII substitute for ``glyph`` in ASCII mode, else ``glyph``.

    Consults ``ASCII_GLYPH_FALLBACKS`` then ``FRAME_GLYPH_FALLBACKS``.
    Unknown glyphs pass through untouched in both modes, so a glyph with no
    assigned fallback can never be swallowed by the resolver.

    Args:
        glyph: The single status-marker character to resolve.

    Returns:
        The mapped ASCII substitute while ASCII mode is on and a mapping
        exists; ``glyph`` unchanged otherwise.
    """
    if not _ASCII_MODE:
        return glyph
    if glyph in ASCII_GLYPH_FALLBACKS:
        return ASCII_GLYPH_FALLBACKS[glyph]
    return FRAME_GLYPH_FALLBACKS.get(glyph, glyph)


def resolve_glyph_text(text: str) -> str:
    """Map every character of ``text`` through the fallback table.

    Identity when ASCII mode is off. Used for composed labels that embed a
    marker next to words ("◐ Transcribing…", "📎 2 files", "Composer ▾");
    ordinary ASCII text passes through unchanged in both modes. Uses
    ``ASCII_GLYPH_FALLBACKS`` only: ``FRAME_GLYPH_FALLBACKS`` is excluded
    because callers pass user text (file names, Inspect rows) and the frame
    characters are ordinary punctuation there.

    Args:
        text: The label text to resolve character by character.

    Returns:
        ``text`` with each known marker replaced by its ASCII substitute
        while ASCII mode is on; ``text`` unchanged otherwise.
    """
    if not _ASCII_MODE:
        return text
    return "".join(ASCII_GLYPH_FALLBACKS.get(char, char) for char in text)


def resolve_chrome_glyphs(text: str) -> str:
    """Map static UI chrome text through ``resolve_glyph`` (including ``·`` and ``…``).

    Must be called ONLY on fixed UI chrome strings, never on user-supplied text
    such as file names or character names.
    """
    if not _ASCII_MODE:
        return text
    return "".join(resolve_glyph(char) for char in text)
