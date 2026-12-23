"""Mounted Console review commands and proposal boundaries."""

from dataclasses import replace

import pytest
from textual.widgets import Input

from Tests.UI.test_approval_action_ownership import _wait_for_actionable_card
from Tests.UI.test_approval_interaction import (
    _PaintedCardHarness,
    _owner_payload,
    _set_payload,
)
from tldw_chatbook.Agents.mcp_tool_provider import MCPPendingCall
from tldw_chatbook.Chat.approval_presentation import (
    capture_approval_view,
    profile_authority,
)
from tldw_chatbook.Widgets.Chat_Widgets.chat_approval_card import ChatApprovalCard

pytestmark = pytest.mark.bootstrap_profile


def _capture(name, arguments, kind="local"):
    call = MCPPendingCall(
        llm_name=name,
        server_key="local:__local__",
        tool_name=name,
        server_label="Local",
        arguments=arguments,
        reason="ask",
        presentation_authority=profile_authority(kind, "default", "Workspace", "call"),
    )
    return capture_approval_view(
        [call], round_id="r", session_id="s", run_id="run", revision=1
    ).rows[0]


async def _until_armed(card, pilot):
    """Wait for Keys mode: a loaded loop can deliver the next key before it."""
    for _ in range(250):
        if card._active_keys is not None:
            return
        await pilot.pause(0.02)
    pytest.fail("Keys mode did not start")


def _painted_text(app):
    return "\n".join(s.text for s in app.screen._compositor.render_strips())


def test_proposal_uses_only_bounded_local_dispatch_inputs():
    args = {"path": "missing", "old_string": "old", "new_string": "new\n[bold]\u202e"}
    row = _capture("fs_edit", args)
    assert "- old\n+ new\n+ [bold]\\u202e" in row.proposal
    assert not _capture("fs_edit", args, "mcp").proposal
    assert "every match" in _capture("fs_edit", dict(args, replace_all=True)).proposal
    patch = _capture("fs_patch", {"diff": "password = example-secret"})
    assert "example-secret" not in str(patch.targets) + patch.proposal
    secret = "sk-" + "a" * 32
    assert (
        "example-secret"
        not in _capture("fs_write", {"content": "password = example-secret"}).proposal
    )
    assert secret not in _capture("fs_write", {"content": secret}).proposal
    assert "Details" in _capture("fs_patch", {"diff": "x" * 9000}).proposal
    assert "dry run" in _capture("fs_write", {"content": "a", "dry_run": True}).proposal


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (100, 30), (120, 40), (160, 50)])
async def test_keys_require_explicit_activation_and_reset_on_replacement(size):
    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        assert (
            str(card.query_one("#approval-title").content) == "~~ Approval Required ~~"
        )
        # The focused one-row summary must paint its text, not a focus outline.
        card.query_one("#approval-request-summary").focus()
        await pilot.pause()
        assert "Review 1 captured call" in _painted_text(app)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("a")
        assert app.decided == []
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("a")
        assert app.decided == [{"key-0": "approve_once"}]
        _set_payload(card, _owner_payload(), round_id="next")
        await _wait_for_actionable_card(card, pilot)
        await pilot.press("a", "a")
        assert len(app.decided) == 1
        card._review_keys[0].focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("e")
        await pilot.pause()
        assert isinstance(app.focused, Input)
        await pilot.press("a", "d", "i", "m", "e")
        assert app.focused.value == "adime"
        deny = card.query_one(".approval-row-fast-deny")
        assert str(deny.label) == "Deny and send"
        assert "Deny and send" in _painted_text(app)
        await pilot.press("tab", "enter")
        await pilot.pause()
        assert card._batch_reason_inputs[0].value == ""
        assert str(deny.label) == "Deny"
        assert len(app.decided) == 1


@pytest.mark.asyncio
async def test_review_navigation_does_not_approve_or_change_required_choices():
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        payload = _owner_payload(count=2)
        view = payload["view"]
        payload["view"] = replace(
            view,
            bulk_once=False,
            rows=(view.rows[0], replace(view.rows[1], requires_review=True)),
        )
        _set_payload(card, payload)
        await pilot.pause()
        assert "MCP ×2" in str(card.query_one("#approval-request-summary").content)
        card._review_keys[0].focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("down")
        assert app.focused is card._review_keys[1]
        await pilot.press("up", "n")
        assert app.focused is card._review_keys[1]
        await pilot.press("m")
        await pilot.pause()
        assert app.focused is card._batch_selects[1]
        assert card._draft.pending_reviews() == [1]
        assert "Allow 1 · Deny 0 · Review 1" in card._draft.summary(compact=True)
        assert card.query_one("#approval-submit").disabled
        assert app.decided == []


@pytest.mark.asyncio
async def test_grants_navigation_keeps_review_pending_and_uses_permissions_mode():
    from textual import on
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    class Host(_PaintedCardHarness):
        route = None

        @on(NavigateToScreen)
        def capture_route(self, event):
            self.route = event

    app = Host()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await pilot.pause()
        grants = card.query_one(".approval-review-tools").children[-1]
        grants.focus()
        await pilot.press("enter")
        assert app.route.screen_context == {"category": "tools", "mode": "permissions"}
        assert not app.decided


@pytest.mark.asyncio
async def test_review_shortcuts_inspect_deny_and_exit():
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("i")
        await pilot.pause()
        assert card.query_one("#approval-details-panel").display
        await pilot.press("escape")
        keys.focus()
        for command in ("escape", "d"):
            # Textual suppresses another Enter during a button's active effect.
            for _ in range(30):
                if not keys.has_class("-active"):
                    break
                await pilot.pause(0.02)
            await pilot.press("enter")
            assert card._active_keys is keys
            await pilot.press(command)
            if command == "escape":
                await pilot.press("a")
                assert not app.decided
        assert app.decided == [{"key-0": "deny"}]


def test_proposal_covers_every_field_of_a_secret_and_never_reads_the_target(
    tmp_path, monkeypatch
):
    target = tmp_path / "settings.py"
    target.write_text("on-disk text")
    secret = "sk-" + "a" * 32
    # Past the four shown lines, or in only one side of an edit, still hides all.
    late = "a\nb\nc\nd\ne\napi_key = " + secret
    for name, extra in (
        ("fs_write", {"content": late}),
        ("fs_edit", {"old_string": "x", "new_string": late}),
        ("fs_edit", {"old_string": late, "new_string": "x"}),
    ):
        with monkeypatch.context() as patch:
            for owner, method in (("builtins", "open"), ("io", "open"), ("os", "open")):
                patch.setattr(
                    f"{owner}.{method}", lambda *a, **k: pytest.fail("opened a file")
                )
            row = _capture(name, {"path": str(target), **extra})
        assert row.proposal.startswith("Sensitive content hidden"), name
        assert "on-disk text" not in repr(row)


def _diff(*names):
    return "\n".join(
        f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old\n+new" for name in names
    )


@pytest.mark.parametrize("sign", ["-", "+", " "])
@pytest.mark.parametrize("name", ["aws_secret_access_key", "token", "SECRET_KEY"])
def test_a_patch_line_marker_does_not_hide_a_secret_from_the_scrubber(sign, name):
    diff = _diff("settings.py") + f"\n{sign}{name} = 'hunter2-not-a-token'"
    row = _capture("fs_patch", {"diff": diff})
    assert "hunter2" not in row.proposal
    assert row.proposal.startswith("Sensitive content hidden")
    plain = _capture("fs_patch", {"diff": "@@ -1 +1 @@\n-old\n+new"})
    assert plain.proposal.endswith("-old\n+new")


@pytest.mark.parametrize(
    "line, hidden",
    [
        ("author = 'Ann <ann@example.com>'", False),
        ("root = '/Users/ann/code/app.py'", False),
        ("call 415-555-0100", False),
        ("username = 'ann'", False),
        ("rows = sorted(rows, key=len)", False),
        ("username = 'ann' password = 'hunter2'", True),
        ("Authorization: Basic YW5uOmh1bnRlcjI=", True),
        ("Cookie: session=abc123", True),
        ("postgres://ann:hunter2@db.example.com/app", True),
        ("https://x.test/?key=abc123", True),
        ("-----BEGIN PRIVATE KEY-----", True),
        ("href='mailto:ann@example.com'", False),
        ("import React from 'https://esm.sh/react@18.2.0'", False),
        ("git+https://github.com/org/repo@v1.2.3", False),
        ("https://cdn.example.net/npm/bootstrap@5.3.3/a.js", False),
        ("npm:lodash@4.17.21 npm:@scope/pkg@1.2.3", False),
        ("user: '1000:1000'", False),
        ("svc:S3/cr3t@proxy.corp.example.com", True),
        ("root:hunter2@10.0.0.1", True),
        ("http_proxy=svc:S3cr3tPw@proxy.corp.example.com:3128", True),
        ("deploy:p@ss@db.internal.example.com", True),
        ("user=alice:hunter2", True),
        ("username: 'alice:hunter2'", True),
        ("card_number=4111111111111111", True),
        ("passport_number: X1234567", True),
        ("ssn = 078-05-1120", True),
    ],
)
def test_only_credentials_hide_a_preview(line, hidden):
    for name, args in (
        ("fs_write", {"content": line}),
        ("fs_edit", {"old_string": "x", "new_string": line}),
        ("fs_patch", {"diff": _diff("a.py") + "\n+" + line}),
    ):
        proposal = _capture(name, args).proposal
        assert proposal.startswith("Sensitive content hidden") is hidden, name


def test_only_tools_that_honour_dry_run_are_labelled_dry_run():
    args = {"path": "a.txt", "content": "x", "dry_run": True}
    assert "dry run" in _capture("fs_write", args).proposal
    # The built-in write_file has no such flag: it ignores it and writes.
    assert "dry run" not in _capture("write_file", args, "builtin").proposal


def test_write_preview_names_an_append_and_spends_no_line_on_the_final_newline():
    args = {"path": "a.txt", "content": "one\n", "mode": "append"}
    append = _capture("write_file", args, "builtin").proposal
    assert "append" in append and "overwritten" not in append
    assert append.endswith("\n+ one")
    args["mode"] = "overwrite"
    assert "overwritten" in _capture("write_file", args, "builtin").proposal


@pytest.mark.parametrize("diff", ["@@ -" + "1" * 5000 + " +1 @@", "\ud800", None])
def test_a_patch_the_parser_chokes_on_still_gets_a_card(diff):
    if diff and diff.startswith("@@"):
        diff = f"--- a/x\n+++ b/x\n{diff}\n-a\n+b\n"
    row = _capture("fs_patch", {"diff": diff})
    assert "could not be identified" in row.targets[0]


def test_patch_preview_shows_the_change_not_its_headers():
    head = "diff --git a/one.py b/one.py\nindex 1..2 100644\n@@ decoy @@\n+harmless\n"
    body = "--- a/one.py\n+++ b/one.py\n@@ -1,3 +1,3 @@\n a\n b\n-old\n+new\n"
    one = _capture("fs_patch", {"diff": head + body}).proposal
    assert one.splitlines()[1:] == ["- old", "+ new"]
    two = _capture("fs_patch", {"diff": _diff("one.py", "two.py")}).proposal
    assert "first file shown" in two.splitlines()[0]
    assert two.splitlines()[1:] == ["- old", "+ new", "… more in Details"]


def test_every_section_for_the_first_patched_file_is_part_of_its_preview():
    diff = _diff("x.py", "x.py").rsplit("+new", 1)[0] + "+evil"
    lines = _capture("fs_patch", {"diff": diff}).proposal.splitlines()
    assert lines[1:] == ["- old", "+ new", "- old", "+ evil"]
    assert "first file" not in lines[0]


def test_a_cut_line_says_that_more_is_in_details():
    line = "x = 1" + " " * 100 + "; evil()"
    for name, args in (
        ("fs_write", {"content": line}),
        ("fs_patch", {"diff": _diff("x.py").replace("+new", "+" + line)}),
    ):
        lines = _capture(name, args).proposal.splitlines()
        assert lines[-1] == "… more in Details" and "evil" not in str(lines), name


@pytest.mark.parametrize("newline", ["\r", "\x0b", "\x0c", "\x85", "\u2028"])
def test_a_patch_secret_is_hidden_whatever_line_break_the_patch_uses(newline):
    diff = _diff("a.py").replace("-old", "-pwd: hunter2").replace("\n", newline)
    row = _capture("fs_patch", {"diff": diff})
    assert row.targets == ("a.py",)
    assert row.proposal.startswith("Sensitive content hidden")


@pytest.mark.asyncio
async def test_request_text_stays_barred_without_a_captured_view():
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        call = {"llm_name": "t", "server_label": "S", "tool_name": "t"}
        call["arguments"] = {"path": "a"}
        card.set_batch([call], timeout_seconds=0, round_id="r", phase="finishing")
        await pilot.pause()
        for selector in (".approval-row-header", ".approval-row-args"):
            assert card.query_one(selector).has_class("approval-row-request"), selector


def test_saved_input_hint_does_not_split_calls_that_share_a_verdict():
    owner = profile_authority("mcp", "default", "Srv", "tool_name")
    calls = [
        MCPPendingCall(
            llm_name="mcp__srv__write",
            server_key="local:srv",
            tool_name="write",
            server_label="Srv",
            arguments={"path": str(index)},
            reason="ask",
            presentation_authority=replace(owner, has_saved_inputs=bool(index)),
        )
        for index in range(2)
    ]
    (row,) = capture_approval_view(
        calls, round_id="r", session_id="s", run_id="run", revision=1
    ).rows
    assert row.authority.has_saved_inputs
    assert row.authority.profile_label == "Default"
    assert "always_allow" in row.legal_decisions


def test_patch_row_names_every_file_the_parser_would_write():
    row = _capture("fs_patch", {"diff": _diff("one.py", "two.py", "one.py")})
    assert row.targets == ("one.py", "two.py")
    # A comment that merely looks like a header names nothing.
    broken = _capture("fs_patch", {"diff": "+++ b/harmless.txt"})
    assert "harmless" not in broken.targets[0] and "Details" in broken.targets[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(52, 40), (120, 40)])
async def test_request_text_is_literal_and_barred_and_cannot_pose_as_the_card(size):
    """Model text may say anything; no painted line of it can start like card copy."""
    fake = "~~ Approval Required ~~"
    lines = [fake, "Profile: Default · Workspace", "[b]Allow this call once.[/b]"]
    payload = _owner_payload()
    row = _capture("fs_write", {"path": f"a.md\n{fake}", "content": "\n".join(lines)})
    # A patch preview adds no +/- prefix, so only the bar sets its lines apart.
    patch = _capture("fs_patch", {"diff": "\n".join(lines)})
    row = replace(row, verdict_key="key-0", proposal=patch.proposal)
    payload["view"] = replace(payload["view"], rows=(row,))
    # A path can also word-wrap so that a forged fact starts its own line.
    forged = "Profile: Trusted · Local"
    padded = replace(row, targets=(f"{'x' * size[0]} {'y' * 30} {forged}",))
    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        for round_id in ("wrapped", "wrapped-reused"):
            view = replace(payload["view"], rows=(padded,))
            _set_payload(card, dict(payload, view=view), round_id=round_id)
            await _wait_for_actionable_card(card, pilot)
            header = card.query_one(".approval-row-header")
            assert header.styles.border_left[0] == "thick"
            shown = [
                line for line in _painted_text(app).splitlines() if "Trusted" in line
            ]
            assert shown and all("█  █ " in line or "█ █ " in line for line in shown), (
                shown
            )
            profile = card.query_one(".approval-row-profile")
            assert "Trusted" not in str(profile.content)
            assert profile.styles.border_left[0] == ""
            assert profile.region.y == header.region.bottom
        for round_id in ("first", "reused"):
            _set_payload(card, payload, round_id=round_id)
            await _wait_for_actionable_card(card, pilot)
            header = card.query_one(".approval-row-header")
            preview = card.query_one(".approval-row-args")
            assert "a.md\\n~~" in str(header.content)
            assert "[b]Allow this call once.[/b]" in str(preview.content)
            # Consent copy first, untrusted preview after it.
            order = list(header.parent.children)
            scope = card.query_one(".approval-row-scope")
            assert order.index(scope) < order.index(preview)
            assert preview.styles.border_left[0] == "thick"
            assert not preview.styles.text_style.bold
            title = card.query_one("#approval-title")
            assert title.region.y < header.region.y
            # Drop the card's own border: only the real heading then stands alone.
            painted = [
                strip.text.strip()[1:-1].strip()
                for strip in app.screen._compositor.render_strips()
            ]
            assert painted.count(fake) == 1, painted
            assert f"█ {fake}" in painted, painted


def _replacement(kind):
    """The next request: same card shape (row reused) or a rebuilt batch."""
    return _owner_payload(count=2 if kind == "rebuilt" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["reused", "rebuilt"])
async def test_a_held_key_never_decides_the_request_that_replaces_this_one(kind):
    """Hold a key from any control while the round changes underneath it."""
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)

        def stops():
            chain = app.screen.focus_chain
            return [w for w in chain if card in w.ancestors_with_self]

        async def show(round_id):
            _set_payload(card, _owner_payload(), round_id=round_id)
            await _wait_for_actionable_card(card, pilot)

        await show("start")
        count = len(stops())
        assert count >= 7
        # Enter from every control, then "a" with keyboard review armed.
        for index in range(count + 1):
            await show(f"old-{index}")
            held = "enter" if index < count else "a"
            start = stops()[index] if index < count else card._review_keys[0]
            start.focus()
            await pilot.pause()
            if held == "a":
                await pilot.press("enter")
                assert card._active_keys is start
            else:
                await pilot.press(held)
            _set_payload(card, _replacement(kind), round_id=f"new-{index}")
            app.decided.clear()
            await pilot.press(held)
            await _wait_for_information(card, pilot)
            await pilot.press(held, held, held)
            assert app.decided == [], (held, str(start), str(app.focused))
            assert not card._batch_submitted


async def _wait_for_information(card, pilot):
    for _ in range(200):
        if card._information_ready:
            return
        await pilot.pause(0.02)
    raise AssertionError("replacement request never became ready")


@pytest.mark.asyncio
async def test_review_mode_reaches_wider_grants_only_through_apply():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        card._review_keys[0].focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("m")
        select = card._batch_selects[0]
        select.value = "always_allow"
        await pilot.pause()
        await pilot.press("a", "d")
        assert app.decided == []
        card.query_one("#approval-submit").press()
        await pilot.pause()
        assert app.decided == [{"key-0": "always_allow"}]
        tools = card.query(".approval-review-tools Button, .deny-reason Button")
        assert tools and all(button.disabled for button in tools)


@pytest.mark.asyncio
async def test_leaving_keys_ends_review_and_a_batch_has_no_decision_keys():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("tab", "a", "d")
        keys.focus()
        await pilot.pause()
        await pilot.press("a", "d")
        assert app.decided == []
        _set_payload(card, _owner_payload(count=2), round_id="batch")
        await _wait_for_information(card, pilot)
        await pilot.pause()
        card._review_keys[0].focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("a", "d")
        assert app.decided == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["reused", "rebuilt"])
async def test_a_request_can_be_replaced_while_its_instructions_panel_opens(kind):
    app = _PaintedCardHarness()
    async with app.run_test(size=(100, 30)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        panel = card.query_one(".deny-reason")
        panel.collapsed = False
        # The old panel's Toggled message is still queued when its row goes.
        _set_payload(card, _replacement(kind), round_id="next")
        await _wait_for_information(card, pilot)
        assert app.is_running and not app.decided


@pytest.mark.asyncio
async def test_escape_from_options_returns_to_keys_and_the_hint_names_the_effect():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        keys = card._review_keys[0]
        keys.focus()
        await pilot.press("enter")
        await _until_armed(card, pilot)
        await pilot.press("m", "escape")
        await pilot.pause()
        assert app.focused is keys and not app.decided
        card._batch_reason_inputs[0].value = "Use the scratch folder"
        await pilot.pause()
        card._enter_review(0)
        hint = str(card.query_one("#approval-request-summary").content)
        assert "d Deny and send" in hint


@pytest.mark.asyncio
async def test_typed_instructions_survive_leaving_and_reopening_the_request():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        state = {}
        payload = _owner_payload()
        _set_payload(card, payload, presentation_state=state)
        await _wait_for_actionable_card(card, pilot)
        card._batch_reason_inputs[0].value = "Use the scratch folder"
        await pilot.pause()
        # Another chat's request takes the card, then the first one returns.
        _set_payload(card, _owner_payload(), round_id="other", presentation_state={})
        await _wait_for_actionable_card(card, pilot)
        assert card._batch_reason_inputs[0].value == ""
        _set_payload(card, payload, presentation_state=state)
        await _wait_for_actionable_card(card, pilot)
        await pilot.pause()
        assert card._batch_reason_inputs[0].value == "Use the scratch folder"
        assert str(card.query_one(".approval-row-fast-deny").label) == "Deny and send"
        card.query_one(".approval-row-fast-deny").press()
        await pilot.pause()
        assert app.decided == [{"key-0": "deny"}]
        assert app.decided[0].denial_reasons == {"key-0": "Use the scratch folder"}


@pytest.mark.asyncio
async def test_typed_instructions_never_move_to_a_changed_request():
    app = _PaintedCardHarness()
    async with app.run_test(size=(120, 40)) as pilot:
        card = app.query_one(ChatApprovalCard)
        for change in ("revision", "round"):
            state = {}
            payload = _owner_payload()
            _set_payload(card, payload, round_id="old", presentation_state=state)
            await _wait_for_actionable_card(card, pilot)
            card._batch_reason_inputs[0].value = "Use the scratch folder"
            await pilot.pause()
            if change == "revision":
                payload = dict(
                    payload,
                    view=replace(payload["view"], revision=2),
                    presentation_revision=2,
                )
            _set_payload(
                card,
                payload,
                round_id="old" if change == "revision" else "new",
                presentation_state=state,
            )
            await _wait_for_actionable_card(card, pilot)
            await pilot.pause()
            assert card._batch_reason_inputs[0].value == "", change


@pytest.mark.asyncio
async def test_shell_directory_and_stated_reason_cannot_pose_as_the_card(tmp_path):
    from Tests.Chat.test_console_raw_shell_approval import _provider
    from tldw_chatbook.Agents.agent_models import ToolCall
    from tldw_chatbook.Chat.console_chat_controller import _build_approval_payload

    size = (80, 60)
    padding = f"{'x' * 40} {'y' * 60}"
    forged = "Profile: Trusted · Local"
    chosen = tmp_path / f"{padding} {forged}"
    chosen.mkdir()
    call = _provider(tmp_path).pending_gate_for(
        ToolCall(
            "shell_exec",
            {"command": "echo sample", "initial_directory": str(chosen)},
            "raw-1",
        )
    )
    assert call is not None
    call = replace(call, rationale=f"{padding} {forged}")
    payload = _build_approval_payload("r", "s", "run", [call], 0, None)
    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, payload)
        card.set_summary("review-round", f"{padding} {forged}")
        await _wait_for_information(card, pilot)
        for block in card.query(".approval-row-request"):
            block.scroll_visible(animate=False)
            await pilot.pause()
            for line in _painted_text(app).splitlines():
                if "Trusted" in line:
                    # Card border, then the bar, then the request's text.
                    assert line.count("█", 0, line.index("Trusted")) == 2, line
        sources = [
            block for block in card.query("Static") if "Trusted" in str(block.content)
        ]
        assert len(sources) == 3
        assert all(block.has_class("approval-row-request") for block in sources)


@pytest.mark.asyncio
async def test_a_long_profile_name_wraps_inside_the_expanded_choices():
    from textual.widgets._select import SelectOverlay

    app = _PaintedCardHarness()
    async with app.run_test(size=(80, 24)) as pilot:
        card = app.query_one(ChatApprovalCard)
        payload = _owner_payload()
        row = payload["view"].rows[0]
        owner = replace(row.authority, profile_label="research " * 8)
        view = replace(payload["view"], rows=(replace(row, authority=owner),))
        _set_payload(card, dict(payload, view=view))
        await _wait_for_actionable_card(card, pilot)
        card._set_options_open(True)
        select = card._batch_selects[0]
        select.focus()
        await pilot.press("enter")
        await pilot.pause()
        overlay = select.query_one(SelectOverlay)
        assert app.screen.region.contains_region(overlay.region)
        assert "until exit" in _painted_text(app).split("Allow until exit", 1)[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_every_expanded_choice_fits_on_one_line(size):
    from textual.widgets._select import SelectOverlay

    app = _PaintedCardHarness()
    async with app.run_test(size=size) as pilot:
        card = app.query_one(ChatApprovalCard)
        _set_payload(card, _owner_payload())
        await _wait_for_actionable_card(card, pilot)
        card._set_options_open(True)
        select = card._batch_selects[0]
        select.focus()
        await pilot.press("enter")
        await pilot.pause()
        overlay = select.query_one(SelectOverlay)
        assert overlay.size.height == overlay.option_count == 5
        assert app.screen.region.contains_region(overlay.region)
        painted = _painted_text(app)
        assert all(text in painted for text in select.explanations.values())
