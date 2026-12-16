"""TASK-25835 / ADR-210 Step 1: footer hints stay truthful when Enter cannot send.

Previously, collapsing the composer could leave "Enter send / queue" behind
with nothing to type into. ADR-210 Step 1 retired composer collapse in favor
of Focus mode (``Ctrl+Shift+F``), where the composer stays live, while
Terminal, Setup-blocked, and Modal-covered states still replace the composer
hint honestly.
"""

from __future__ import annotations


def _labels(shortcuts):
    return {pair[0]: pair[1] for pair in shortcuts}


def test_collapsed_composer_footer_variant_retired_and_focus_mode_keeps_send() -> None:
    from tldw_chatbook.UI.Screens import chat_screen

    assert not hasattr(chat_screen, "CONSOLE_WORKBENCH_SHORTCUTS_COMPOSER_COLLAPSED")
    base = _labels(chat_screen.CONSOLE_WORKBENCH_SHORTCUTS)
    assert base["Enter"] == "send"
    assert base["F6"] == "pane"


def test_non_composer_variants_drop_send_hint_and_name_way_back() -> None:
    """States that hide or block the composer never claim Enter sends to chat."""
    from tldw_chatbook.UI.Screens.chat_screen import (
        CONSOLE_WORKBENCH_SHORTCUTS_COVERED,
        CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED,
        CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL,
    )

    for variant in (
        CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED,
        CONSOLE_WORKBENCH_SHORTCUTS_COVERED,
        CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL,
    ):
        assert _labels(variant).get("Enter") not in {"send", "send / queue"}

    assert _labels(CONSOLE_WORKBENCH_SHORTCUTS_SETUP_BLOCKED)["Enter"] == "continue setup"
    assert _labels(CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL)["Ctrl+]"] == "release input"
    assert _labels(CONSOLE_WORKBENCH_SHORTCUTS_COVERED)["Ctrl+P"] == "palette"


def test_surviving_footer_variants_keep_the_rest_of_the_vocabulary() -> None:
    from tldw_chatbook.UI.Screens.chat_screen import (
        CONSOLE_WORKBENCH_SHORTCUTS,
        CONSOLE_WORKBENCH_SHORTCUTS_SINGLE_PANE,
        CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL,
    )

    base = _labels(CONSOLE_WORKBENCH_SHORTCUTS)
    single_pane = _labels(CONSOLE_WORKBENCH_SHORTCUTS_SINGLE_PANE)
    for key in ("Enter", "F6", "F1", "Ctrl+K", "Ctrl+T", "Alt+I", "Ctrl+P"):
        assert single_pane[key] == base[key]

    terminal = _labels(CONSOLE_WORKBENCH_SHORTCUTS_TERMINAL)
    for key in ("F6", "F1", "Ctrl+P"):
        assert terminal[key] == base[key]
