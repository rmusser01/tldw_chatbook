"""TASK-47902: Console failure messages point at a short help section.

Every pointer names a real heading of the help page, so a renamed heading
fails here, and each section must stay short.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat import console_help_links as links

REPO = Path(__file__).resolve().parents[2]
CONSOLE_GUIDE = REPO / "Docs" / "User_Guide" / "console"
HELP_LINKS = {
    "context": links.CONTEXT_HELP,
    "agent stopped": links.AGENT_STOPPED_HELP,
    "folder": links.FOLDER_HELP,
    "stall": links.STALL_HELP,
}
#: "Short": the help page exists because the Console guide runs 3,400 lines.
MAX_SECTION_LINES = 20
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MORE_LINK = re.compile(r"\]\(([^)#\s]+\.md)#([^)\s]+)\)")


def _slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, punctuation dropped, spaces to '-'."""
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def _sections(page: Path) -> dict[str, list[str]]:
    """Map each heading's anchor to the lines up to the next same-or-higher heading."""
    lines = page.read_text(encoding="utf-8").splitlines()
    found: dict[str, list[str]] = {}
    for index, line in enumerate(lines):
        match = _HEADING.match(line)
        if not match:
            continue
        level = len(match.group(1))
        body = []
        for later in lines[index + 1 :]:
            other = _HEADING.match(later)
            if other and len(other.group(1)) <= level:
                break
            body.append(later)
        found[_slug(match.group(2))] = body
    return found


def _target(label: str) -> tuple[Path, str]:
    """Map "Help: User Guide ▸ When a send fails ▸ <heading>" to its anchor."""
    prefix = "Help: User Guide ▸ When a send fails ▸ "
    assert label.startswith(prefix), label
    assert "http" not in label, "a raw URL does not render in plain rows"
    return REPO / links.HELP_GUIDE, _slug(label.removeprefix(prefix))


@pytest.mark.parametrize("topic", sorted(HELP_LINKS))
def test_help_label_names_a_short_console_guide_section(topic):
    page, anchor = _target(HELP_LINKS[topic])
    assert page.parent == CONSOLE_GUIDE and page.is_file(), page
    assert page.read_text(encoding="utf-8").startswith(
        "# Console: when a send fails"
    ), "the label's page name no longer matches the page title"
    sections = _sections(page)
    assert anchor in sections, f"{topic}: no heading with anchor #{anchor}"
    body = [line for line in sections[anchor] if line.strip()]
    assert 0 < len(body) <= MAX_SECTION_LINES, (topic, len(body))


def test_help_page_more_links_resolve_to_real_headings():
    page = REPO / links.HELP_GUIDE
    targets = _MORE_LINK.findall(page.read_text(encoding="utf-8"))
    assert len(targets) == len(HELP_LINKS)
    for name, anchor in targets:
        assert anchor in _sections(CONSOLE_GUIDE / name), f"{name}#{anchor}"


def test_slug_matches_githubs_rule_for_an_em_dash_heading():
    assert (
        _slug("Agent run budget — how long and how expensive one reply may get")
        == "agent-run-budget--how-long-and-how-expensive-one-reply-may-get"
    )


@pytest.mark.parametrize(
    "cause", ["NO_INPUT_CAPACITY", "MANDATORY_EXCEEDS", "NOTHING_TO_COMPACT"]
)
@pytest.mark.parametrize("estimated", [True, False])
def test_context_refusal_ends_with_the_context_help_link(cause, estimated):
    from tldw_chatbook.Chat.console_context_budget_copy import (
        ContextOverflowCause,
        context_overflow_alert_copy,
    )

    copy = context_overflow_alert_copy(
        ContextOverflowCause[cause],
        model="m",
        window_tokens=4096,
        window_estimated=estimated,
        response_tokens=4096,
        input_ceiling_tokens=0,
    )

    assert copy.startswith("Your message was not sent")
    assert copy.endswith(f" {links.CONTEXT_HELP}")


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"first_token": True}, {"first_token": True, "redirected": True}],
)
def test_stream_stall_copy_ends_with_the_stall_help_link(kwargs):
    from tldw_chatbook.Chat.provider_failures import (
        console_failure_copy,
        describe_stream_failure,
    )
    from tldw_chatbook.Chat.stream_stall_watchdog import StreamStallError

    stall = StreamStallError(90, "openai", **kwargs)

    assert describe_stream_failure(stall).endswith(f" {links.STALL_HELP}")
    assert console_failure_copy(stall, "Agent run failed").endswith(links.STALL_HELP)


def test_other_provider_failures_carry_no_stall_link():
    from tldw_chatbook.Chat.provider_failures import describe_stream_failure

    assert "Help:" not in describe_stream_failure(ConnectionRefusedError("x"))


def _stuck(reason: str, final_text: str = ""):
    from tldw_chatbook.Agents.agent_models import RUN_STUCK, STEP_ERROR

    step = SimpleNamespace(kind=STEP_ERROR, summary=reason)
    return SimpleNamespace(status=RUN_STUCK, steps=[step], final_text=final_text)


@pytest.mark.parametrize(
    "reason",
    [
        "2 consecutive empty responses from provider 'llama_cpp' model 'm'",
        "Agent stopped: it kept calling fs_read with the same arguments (3 times)",
        "",
    ],
)
def test_stuck_agent_run_links_the_agent_stopped_help(reason):
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    copy = ConsoleChatController._agent_failure_visible_copy(_stuck(reason))

    assert copy.startswith(("Agent run stuck:", "Agent stopped:")) and reason in copy
    assert copy.endswith(f" {links.AGENT_STOPPED_HELP}")


def test_stuck_help_link_keeps_the_wrapup_summary_last_and_dedupable():
    from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController

    copy = ConsoleChatController._agent_failure_visible_copy(
        _stuck("step budget exhausted", final_text="Did A and B.")
    )

    assert copy.endswith(f"{links.AGENT_STOPPED_HELP}\n\nDid A and B.")
    deduped = ConsoleChatController._without_duplicated_summary(
        copy, "Did A and B.", "Did A and B."
    )
    assert deduped.endswith(links.AGENT_STOPPED_HELP)


@pytest.mark.bootstrap_profile  # the inventory reads config, as its own tests do
def test_folder_tool_locks_link_the_folder_help():
    from Tests.UI.test_console_tool_inventory import _base_tools_cfg, _items_by_id
    from tldw_chatbook.Chat.console_tool_inventory import (
        ToolLockReason,
        build_console_tool_inventory,
    )

    no_roots = _items_by_id(
        build_console_tool_inventory(tools_config=_base_tools_cfg(), admitted_roots=())
    )
    read_only = _items_by_id(
        build_console_tool_inventory(
            tools_config=_base_tools_cfg(),
            admitted_roots=("repo",),
            any_write_binding=False,
        )
    )

    for item, reason in (
        (no_roots["local:fs_read"], ToolLockReason.NO_ADMITTED_ROOTS),
        (no_roots["virtual_cli:virtual_cli"], ToolLockReason.NO_ADMITTED_ROOTS),
        (read_only["local:fs_write"], ToolLockReason.READ_ONLY_BINDING),
    ):
        assert item.lock_reason is reason
        assert item.lock_detail.endswith(f" {links.FOLDER_HELP}")
