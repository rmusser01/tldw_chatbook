"""Console agent-transcript styling contracts in source and production CSS."""

import re
from pathlib import Path

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
)
from tldw_chatbook.Widgets.Console.console_transcript import ConsoleTranscriptMessage


# ADR-161 task 10: the console-owned transcript rules ride the boot bundle
# via features/_console{,_panels}.tcss (the TASK-25812 console screen sheet
# was dissolved -- it always rode the boot parse anyway). The generated arm
# of this contract is the bundle itself: "the styling the running app loads".
_GENERATED = (Path("tldw_chatbook/css/tldw_cli_modular.tcss"),)
_STYLESHEETS = (
    (
        Path("tldw_chatbook/css/features/_console.tcss"),
        Path("tldw_chatbook/css/features/_console_panels.tcss"),
    ),
    _GENERATED,
)


def _stylesheet_text(entry) -> tuple[str, str]:
    """(label, text) for one contract arm -- a path or a union of paths."""
    if isinstance(entry, Path):
        return entry.name, entry.read_text(encoding="utf-8")
    return (
        " + ".join(p.name for p in entry),
        "\n".join(p.read_text(encoding="utf-8") for p in entry),
    )


def _detok(value: str) -> str:
    """Resolve the ADR-161 sizing-scale tokens to their literal values."""
    resolved = value
    for pattern, repl in (
        (r"\$ds-space-(\d+)", r"\1"),
        (r"\$ds-size-(\d+)", r"\1"),
        (r"\$ds-percent-(\d+)", r"\1%"),
        (r"\$ds-fr-(\d+)", r"\1fr"),
        (r"\$ds-width-full", "100%"),
        (r"\$ds-height-full", "100%"),
        (r"\$ds-width-fill", "1fr"),
        (r"\$ds-height-fill", "1fr"),
    ):
        resolved = re.sub(pattern, repl, resolved)
    return resolved


def _css_block(text: str, selector: str) -> str:
    """Return the declaration block for one exact selector in a selector list."""
    uncommented = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    for match in re.finditer(r"\{(?P<body>[^{}]*)\}", uncommented, re.DOTALL):
        prefix = uncommented[: match.start()]
        selector_start = max(prefix.rfind("}"), prefix.rfind(";")) + 1
        selectors = {
            item.strip() for item in prefix[selector_start : match.start()].split(",")
        }
        if selector in selectors:
            return match.group("body")
    raise AssertionError(f"missing stylesheet selector: {selector}")


def test_tool_message_row_has_tool_class():
    msg = ConsoleChatMessage(
        role=ConsoleMessageRole.TOOL, content="called calculator -> 42"
    )
    row = ConsoleTranscriptMessage(msg)
    assert "console-transcript-message-tool" in row.classes
    assert "console-transcript-message" in row.classes


def test_tool_row_class_is_styled_in_source_and_bundle():
    for entry in _STYLESHEETS:
        label, text = _stylesheet_text(entry)
        assert ".console-transcript-message-tool" in text, label


def test_agent_rail_section_css_is_styled_in_source_and_bundle():
    for entry in _STYLESHEETS:
        label, text = _stylesheet_text(entry)
        assert ".console-agent-section-steps" in text, label


def test_tool_diff_row_class_is_styled_in_source_and_bundle():
    """TASK-1366: the inline diff row under a file-write TOOL marker."""
    for entry in _STYLESHEETS:
        label, text = _stylesheet_text(entry)
        assert ".console-transcript-tool-diff" in text, label


def test_assistant_turn_stylesheet_contract_in_source_and_bundle() -> None:
    """The generated app bundle must carry every authored ownership rule."""
    contract = {
        ".console-assistant-turn": (
            "height: auto;",
            "background: $ds-surface-panel;",
        ),
        ".console-assistant-activity-stack": ("height: auto;",),
        ".console-activity-disclosure": (
            "height: auto;",
            "background: $ds-surface-raised;",
        ),
        ".console-activity-header": ("height: 1;", "width: 100%;"),
        ".console-activity-label": (
            "width: 1fr;",
            "min-width: 0;",
            "text-wrap: nowrap;",
            "text-overflow: ellipsis;",
        ),
        ".console-activity-status": (
            "width: 9;",
            "min-width: 9;",
            "max-width: 9;",
            "color: $ds-text-primary;",
            "text-align: right;",
        ),
        ".console-activity-status:ansi": ("color: $ds-text-primary;",),
        ".console-activity-header:focus": (
            "background: $ds-focus-bg;",
            "color: $ds-focus-fg;",
            "text-style: bold underline;",
        ),
        ".console-activity-header-selected": (
            "background: $ds-focus-bg;",
            "color: $ds-focus-fg;",
            "text-style: bold;",
        ),
        ".console-activity-disclosure-selected > .console-activity-action-stack": (
            "background: $ds-focus-bg;",
            "color: $ds-focus-fg;",
        ),
        ".console-activity-detail-stack": (
            "height: auto;",
            "border: solid $ds-grid-line;",
        ),
        ".console-activity-disclosure-expanded > .console-activity-detail-stack": (
            "background: $ds-surface-panel;",
        ),
        ".console-activity-detail-stack .console-transcript-tool-diff": (
            "padding: 0 0 0 2;",
        ),
        ".console-assistant-turn > .console-transcript-message-selected": (
            "background: $ds-focus-bg;",
            "color: $ds-focus-fg;",
        ),
    }
    status_contract = {
        ".console-activity-status-success": "$ds-status-ready 10%",
        ".console-activity-status-blocked": "$ds-status-blocked 16%",
        # task-32279: the three narrowed refusal states share the blocked
        # tint -- the state itself is carried by the word, never the colour.
        ".console-activity-status-denied": "$ds-status-blocked 16%",
        ".console-activity-status-blocked_off": "$ds-status-blocked 16%",
        ".console-activity-status-blocked_kill_switch": "$ds-status-blocked 16%",
        ".console-activity-status-failed": "$ds-status-error 16%",
        ".console-activity-status-done": "$ds-surface-panel",
        ".console-activity-status-stopped": "$ds-status-warning 12%",
        ".console-activity-status-unavailable": "$ds-status-warning 12%",
    }
    # Their tints need full-strength ink to reach 4.5:1 in every theme; the
    # others take the base rule's colour.
    full_ink = {
        ".console-activity-status-success",
        ".console-activity-status-stopped",
        ".console-activity-status-unavailable",
    }
    # task-32279: refusal copy is longer than the standard nine-cell column,
    # so each one widens it the way the proprietary-thinking state already
    # does -- otherwise "blocked (kill switch)" renders clipped.
    status_width_contract = {
        ".console-activity-status-denied": 15,
        ".console-activity-status-blocked_off": 15,
        ".console-activity-status-blocked_kill_switch": 23,
    }

    for entry in _STYLESHEETS:
        label, text = _stylesheet_text(entry)
        # ADR-161 task 10: the console sources were tokenized on arrival;
        # resolve the sizing-scale tokens so the contract stays written in
        # its canonical literal geometry.
        text = _detok(text)
        for selector, declarations in contract.items():
            block = _css_block(text, selector)
            for declaration in declarations:
                assert declaration in block, f"{label}: {selector} lacks {declaration}"
        for selector, token in status_contract.items():
            block = _css_block(text, selector)
            assert f"background: {token};" in block
            if selector in full_ink:
                assert "color: auto 100%;" in block
            else:
                assert " color:" not in block
        for selector, width in status_width_contract.items():
            block = _css_block(text, selector)
            for declaration in ("width", "min-width", "max-width"):
                assert f"{declaration}: {width};" in block

        focused_status = _css_block(
            text, ".console-activity-header:focus > .console-activity-status"
        )
        selected_status = _css_block(
            text, ".console-activity-header-selected > .console-activity-status"
        )
        for block in (focused_status, selected_status):
            assert "background: $ds-surface-panel;" in block
            assert "color: $ds-text-primary;" in block
            assert "text-style: bold underline;" in block

        dark = _css_block(text, ".-dark-mode .console-assistant-turn")
        light = _css_block(text, ".-light-mode .console-assistant-turn")
        assert "border-left: tall $ds-chat-assistant-accent-dark;" in dark
        assert "border-left: tall $ds-chat-assistant-accent-light;" in light
        assert "border:" not in dark
        assert "border:" not in light
