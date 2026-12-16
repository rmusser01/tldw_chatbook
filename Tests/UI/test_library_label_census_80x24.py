"""TASK-34000.32 (S-16): Library labels fit at 80x24, or say they do not.

At 80x24 the review read the Reader's rows as "Find  Read later  Use in
Console  M" and "Read (selected)  Analysis  Highligh": Info and More off
the pane with nothing saying so. The action row now stacks (8b9041834f);
this file pins the mode row ("✓ Read", TASK-45400.7's unpadded mark) and,
from Task 5, a painted label census over the Library routes the review
named. Real app stylesheet throughout: a headless label test without it
passed while the label was cut (lesson TASK-34100.7).

The mode presses are the user's clicks, posted terminal-shaped
(``_terminal_click``); a programmatic ``press()`` is not the user's move.
Opening the Reader is setup, not the subject, and keeps ``press()``.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Checkbox, Input, RadioButton, Static

from Tests.UI.test_library_media_editor_dirty_escape import _terminal_click
from Tests.UI.test_library_shell import (
    LibraryProductionCSSHarness,
    _active_library_screen,
    _build_test_app,
    _LibraryEvidenceGates,
    _new_library_onboarding_app,
    _seed_conversations,
    _two_media_items,
    _wait_for_condition,
    _wait_for_evidence_round,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_content_evidence import LibraryEvidenceStatus
from tldw_chatbook.Library.library_rail_state import LibraryLifecycle
from tldw_chatbook.Library.library_shell_state import (
    LIBRARY_ROW_BROWSE_NOTES,
    LIBRARY_ROW_INGEST_MEDIA,
)

pytestmark = pytest.mark.bootstrap_profile

MODES = (("read", "Read"), ("analysis", "Analysis"), ("highlights", "Highlights"), ("info", "Info"))

#: Task 3's reveal label on each host (``file_manager_reveal_label``).
REVEAL_LABELS = {
    "darwin": "Show in Finder",
    "win32": "Show in folder",
    "linux": "Show in folder",
}


def _painted(host, region) -> str:
    strips = list(host.screen._compositor.render_strips())
    return "\n".join(
        strips[y].crop(region.x, region.right).text
        for y in range(region.y, min(region.bottom, len(strips)))
    )


def painted_whole(painted: str, label: str) -> bool:
    """Whether ``label`` is painted exactly, bounded on both sides.

    TASK-34000.32 fix round 0: a bare ``label in painted`` read "Information
    ab" -- a longer label cut at the pane edge -- as "Info" painted whole.
    Whole means the exact label with no letter or digit before it, and no
    letter, digit or "…" after it (a run-on, or an ellipsis cut). A mark
    that is not a word character may sit beside it ("✓ Read", "○ Find",
    "More ▴"), and a label wrapped onto two lines never matches. Every
    region-level label check in this file goes through here, the census
    included.

    Its limit (review M-2): a whole-word prefix of a longer label still
    passes ("More" in "More actio"), and so does a label against a border
    ("Info│"). Against a copied expectation that hides a production label
    lengthened and then cut at a word or a border, so the Reader's buttons
    are also read one by one against their live labels
    (:func:`assert_buttons_painted_whole`).
    """
    return re.search(rf"(?<!\w){re.escape(label)}(?![\w…])", painted) is not None


def assert_painted_whole(painted: str, labels, *, context) -> None:
    """Assert every label in ``labels`` is :func:`painted_whole` in ``painted``."""
    missing = [label for label in labels if not painted_whole(painted, label)]
    assert not missing, (context, missing, painted)


def assert_buttons_painted_whole(host, container, *, context) -> list[str]:
    """Every Button in ``container`` paints its own live label, exactly, in its own box.

    Review M-2: the expectation is the widget's label, not a copy, and the
    text read is the button's own cells, so a label cut at a word boundary
    or under a border no longer passes. A button pushed past its row reads
    whatever is painted where it was laid out, which is never its label.

    Returns:
        The labels read, in DOM order.
    """
    labels = []
    for button in container.query(Button):
        label = " ".join(str(button.label).split())
        painted = " ".join(_painted(host, button.region).split())
        assert painted == label, (context, label, painted)
        labels.append(label)
    assert labels, (context, "no buttons")
    return labels


async def _settle_paint(screen, pilot, *, passes: int = 20) -> None:
    """Wait for two identical consecutive frames.

    The Reader's primary row stacks on its first ``Resize`` (the viewer's
    ``on_resize``), so a frame painted after a single pause can be the
    pre-stack one (pre-flight D9).

    Text only (review M-4): two identical frames can fall inside a
    timer-driven transient, such as Textual's 0.2 s ``-active`` press flash
    after a click. A claim about style waits for the state it depends on
    first (see ``_painted_mode_style``).
    """
    previous = None
    for _ in range(passes):
        await pilot.pause()
        frame = "\n".join(strip.text for strip in screen._compositor.render_strips())
        if frame == previous:
            return
        previous = frame
    pytest.fail("the screen never painted two identical frames")


def _reader_host(media=None):
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=_two_media_items() if media is None else media)
    return LibraryProductionCSSHarness(app)


async def _open_reader(screen, pilot) -> None:
    """Setup, not the subject: Browse ▸ Media, open row 1, wait for its detail."""
    screen.query_one("#library-row-browse-media", Button).press()
    row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
    row.press()
    await _wait_for_condition(
        pilot,
        lambda: screen._media_state.reader_session.loaded_id is not None
        and screen._media_state.reader_session.pending_request is None
        and screen._media_state.detail is not None,
        message="the Reader never loaded row 1",
    )
    await _wait_for_selector(screen, pilot, "#library-media-reader-mode-toolbar")
    await _settle_paint(screen, pilot)


async def _wait_for_active_mode(screen, pilot, mode: str) -> None:
    """The "✓ " mark exists only on the rebuilt mode row (TASK-34000.32)."""
    await _wait_for_condition(
        pilot,
        lambda: str(
            screen.query_one(f"#library-media-reader-select-{mode}", Button).label
        ).startswith("✓ "),
        message=f"the {mode} tab never became the active one",
    )


def _painted_style(host, widget, text: str):
    """The painted style of the segment that carries ``text`` on ``widget``'s row."""
    strips = list(host.screen._compositor.render_strips())
    for segment in strips[widget.region.y]:
        if text in segment.text:
            return segment.style
    return None


def _assert_rows_whole(host, screen, active: str, *, more_label: str) -> None:
    """The mode row and the primary row, read from the painted frame."""
    modes = _painted(host, screen.query_one("#library-media-reader-mode-toolbar").region)
    assert_painted_whole(
        modes,
        [f"✓ {other}" if other_mode == active else other for other_mode, other in MODES],
        context=active,
    )
    # One mark: a stray "✓" before a mode the user did not pick would still
    # leave that mode's bare name bounded.
    assert modes.count("✓") == 1, (active, modes)
    actions = _painted(
        host, screen.query_one("#library-media-reader-primary-toolbar").region
    )
    assert_painted_whole(
        actions,
        ("Find", "Note", "Read later", "Use in Console", more_label),
        context=active,
    )
    for selector in (
        "#library-media-reader-mode-toolbar",
        "#library-media-reader-primary-toolbar",
    ):
        assert_buttons_painted_whole(
            host, screen.query_one(selector), context=(active, selector)
        )


def test_painted_whole_is_bounded_on_both_sides():
    """Fix round 0: the label check this file (and the census) leans on
    cannot read a cut label as whole. A self-test of the helper, so it
    passes on any tree; the painted tests' controls are in the task report.
    """
    row = "  ✓ Read  Analysis  Highlights  Information ab"
    assert painted_whole(row, "✓ Read")
    assert painted_whole(row, "Analysis")
    assert not painted_whole(row, "Info")  # a run-on: a longer label, cut
    assert not painted_whole("  Keywords…  ", "Keywords")  # an ellipsis cut
    assert not painted_whole("  Highlight ", "Highlights")  # cut short
    assert not painted_whole("  xFind  ", "Find")  # a letter before it
    assert painted_whole("  ○ Find  Note", "Find")
    assert painted_whole("  Use in Console  More ▴ ", "More ▴")
    assert not painted_whole("  Show in\n  Finder ", "Show in Finder")  # wrapped
    # The limit the docstring states: a whole-word prefix, or a border right
    # after the label, still passes; assert_buttons_painted_whole closes it.
    assert painted_whole("  More actio", "More")
    assert painted_whole(" Info│", "Info")


def test_the_active_mode_reads_check_and_the_row_fits_the_narrowest_reader():
    """AC#7: "✓ Read" (never "(selected)"), and every mode's row fits the
    narrowest pinned Reader (46 content cells at 100x30).

    RED on d8e6e3b175: ``_mode_toolbar_labels`` does not exist; the composed
    label was "Read (selected)" and the row needed 47 cells.
    """
    from tldw_chatbook.Library.library_media_viewer_state import (
        build_library_media_viewer_state,
    )
    from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

    state = build_library_media_viewer_state(
        {"id": 1, "title": "t", "type": "article", "content": "x"}
    )
    assert LibraryMediaViewer(state, reader_mode="read")._mode_toolbar_labels() == (
        "✓ Read",
        "Analysis",
        "Highlights",
        "Info",
    )
    for mode, _label in MODES:
        viewer = LibraryMediaViewer(state, reader_mode=mode)
        labels = viewer._mode_toolbar_labels()
        assert sum(label.startswith("✓ ") for label in labels) == 1, labels
        assert not any("(selected)" in label for label in labels), labels
        assert viewer._mode_toolbar_one_row_min_width() <= 46, (mode, labels)


@pytest.mark.parametrize("size", [(80, 24), (100, 30)], ids=["80x24", "100x30"])
async def test_every_reader_mode_and_action_is_painted_whole(size):
    """AC#7: at 80x24 (and the narrowest Reader, 100x30) every mode and
    every primary action is painted whole, and the active mode wears "✓ ".

    RED on d8e6e3b175: the label was "Read (selected)", so the wait for
    "✓ " times out ("the read tab never became the active one"). The
    whole-label half is a guard there (the Reader is 70 cells at 80x24);
    Step 2 proves it can fail. The unfocused active label's painted cells
    are underlined: the Library sheet's emphasis rule applies (every Button
    here is bold already, so bold alone would prove nothing).
    """
    host = _reader_host()
    async with host.run_test(size=size) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_reader(screen, pilot)
        await _wait_for_active_mode(screen, pilot, "read")
        # The emphasis rule (Library sheet) paints, not only the mark. Read
        # before any mode click: a focused compact Button is underlined by
        # its own focus style, which would hide a rule that never applied.
        read = screen.query_one("#library-media-reader-select-read", Button)
        assert screen.focused is not read, screen.focused
        style = _painted_style(host, read, "✓ Read")
        assert style is not None and style.underline, style
        for mode, _label in MODES:
            await _terminal_click(
                host,
                pilot,
                screen.query_one(f"#library-media-reader-select-{mode}", Button),
            )
            await _wait_for_active_mode(screen, pilot, mode)
            await _settle_paint(screen, pilot)
            _assert_rows_whole(host, screen, mode, more_label="More")


@pytest.mark.parametrize("platform", sorted(REVEAL_LABELS))
async def test_the_reveal_action_is_painted_whole_at_80x24(monkeypatch, platform):
    """AC#7 with More open on a local original: Task 3's host label ("Show
    in Finder" / "Show in folder") and its neighbours are painted whole at
    80x24, and the rows above keep "✓ Read" and every action whole.

    The original is mocked as present through the probe's own seam
    (``existing_regular_file``) and the host through the reveal module's own
    ``sys`` / ``shutil`` names; nothing is revealed.

    RED on d8e6e3b175: the wait for "✓ " times out ("the read tab never
    became the active one"). The More-strip half is a guard there; Step 2's
    negative control proves it can fail.
    """
    from tldw_chatbook.Utils import file_manager_reveal

    monkeypatch.setattr(file_manager_reveal, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        file_manager_reveal,
        "shutil",
        SimpleNamespace(which=lambda _name: "/usr/bin/gdbus"),
    )
    monkeypatch.setattr(
        file_manager_reveal,
        "existing_regular_file",
        lambda candidates: next(iter(candidates), ""),
    )

    def never(_path):
        raise AssertionError("nothing is revealed in a paint check")

    monkeypatch.setattr(file_manager_reveal, "reveal_in_file_manager", never)
    label = REVEAL_LABELS[platform]
    media = _two_media_items()
    media[0]["url"] = f"file:///Users/reader/{platform}/retrieval practice.pdf"
    host = _reader_host(media)
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_reader(screen, pilot)
        await _wait_for_active_mode(screen, pilot, "read")
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-reader-more", Button)
        )
        await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
        # Re-queried each poll: a recompose can replace the strip mid-wait.
        await _wait_for_condition(
            pilot,
            lambda: bool(
                screen.query("#library-media-reader-more-actions #library-media-open-original")
            )
            and bool(screen.query("#library-media-reader-more-actions #library-media-delete")),
            message=lambda: (
                "the More strip never offered the reveal: "
                f"{[str(b.label) for b in screen.query('#library-media-reader-more-actions Button')]}"
            ),
        )
        assert str(screen.query_one("#library-media-open-original", Button).label) == (
            label
        )
        await _settle_paint(screen, pilot)
        strip = _painted(
            host, screen.query_one("#library-media-reader-more-actions").region
        )
        assert_painted_whole(
            strip, ("Edit metadata", label, "Move to trash"), context=platform
        )
        assert_buttons_painted_whole(
            host,
            screen.query_one("#library-media-reader-more-actions"),
            context=platform,
        )
        _assert_rows_whole(host, screen, "read", more_label="More ▴")


#: Fix round 1 (review I-1): themes where the active mode's ink fell below
#: AA before the fix. tokyo-night (Textual's own): 2.33:1 on the focus fill
#: (hover 6.77, a guard there). industrial_gearworks (an app theme): 3.53:1
#: on the focus fill and 3.47:1 on the hover fill, so it pins both rules.
#: textual-dark cleared the focus fill by 0.07 and cannot pin this. Not
#: paradise_virtua or earthy_nature: there the house hover ink itself
#: ($ds-hover-fg, every hovered Button) is below AA on the hover fill.
LOW_CONTRAST_THEMES = ("tokyo-night", "industrial_gearworks")


def _contrast(style) -> float:
    """WCAG contrast of a painted segment's foreground on its background."""

    def luminance(color) -> float:
        def channel(value: int) -> float:
            c = value / 255
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        red, green, blue = color.get_truecolor()
        return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue)

    lighter, darker = sorted(
        (luminance(style.color), luminance(style.bgcolor)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


async def _painted_mode_style(host, screen, pilot, mode: str, label: str, *, state):
    """The painted style of "✓ <label>" once ``state(button)`` holds and paint settles.

    A style claim waits for the state it is about (focus, hover, the press
    flash gone), never for frame stability alone: ``_settle_paint`` compares
    text, and two identical frames can fall inside Textual's 0.2 s ``-active``
    press flash (review M-4).
    """
    selector = f"#library-media-reader-select-{mode}"
    await _wait_for_condition(
        pilot,
        lambda: state(screen.query_one(selector, Button))
        and not screen.query_one(selector, Button).has_class("-active"),
        message=lambda: f"{selector} never reached the state under test",
    )
    await _settle_paint(screen, pilot)
    button = screen.query_one(selector, Button)
    assert state(button), (mode, screen.focused, button.mouse_hover)
    style = _painted_style(host, button, f"✓ {label}")
    assert style is not None, (mode, _painted(host, button.region))
    return style


@pytest.mark.parametrize("theme", LOW_CONTRAST_THEMES)
async def test_the_active_mode_reads_at_aa_when_focused_or_hovered(theme):
    """Review I-1: the active mode's "✓ <label>" keeps at least 4.5:1 on its
    painted fill while focused (where every mode click leaves focus) and
    while hovered.

    RED on 56403a1f21: the active rule (0,2,0) beat ``Button:focus`` and
    ``Button:hover`` (0,1,1) for ``color``, so the label painted
    ``$ds-active-fg`` over the focus or hover fill.
    """
    from tldw_chatbook.css.Themes.themes import ALL_THEMES

    host = _reader_host()
    async with host.run_test(size=(80, 24)) as pilot:
        # Registered as TldwCli registers them; Textual's own are built in.
        for registered in ALL_THEMES:
            host.register_theme(registered)
        host.theme = theme
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _open_reader(screen, pilot)
        await _wait_for_active_mode(screen, pilot, "read")

        # Hovered, not focused: focus is still where opening the Reader left
        # it (asserted), and the user's mouse moves onto "✓ Read".
        assert screen.focused is not screen.query_one(
            "#library-media-reader-select-read", Button
        ), screen.focused
        await pilot.hover("#library-media-reader-select-read")
        hovered = await _painted_mode_style(
            host,
            screen,
            pilot,
            "read",
            "Read",
            state=lambda b: b.mouse_hover and screen.focused is not b,
        )
        assert _contrast(hovered) >= 4.5, (theme, "hover", _contrast(hovered), hovered)

        # Focused, not hovered: the user's click on Analysis leaves focus on
        # it; the mouse then moves off the row.
        await _terminal_click(
            host, pilot, screen.query_one("#library-media-reader-select-analysis", Button)
        )
        await _wait_for_active_mode(screen, pilot, "analysis")
        await pilot.hover("#library-media-reader-primary-toolbar", offset=(0, 0))
        focused = await _painted_mode_style(
            host,
            screen,
            pilot,
            "analysis",
            "Analysis",
            state=lambda b: screen.focused is b and not b.mouse_hover,
        )
        assert _contrast(focused) >= 4.5, (theme, "focus", _contrast(focused), focused)

        # Review M-1: Tab on to Highlights (not the active mode). Focused, it
        # must not wear the active mode's underline.
        await pilot.press("tab")
        highlights = screen.query_one("#library-media-reader-select-highlights", Button)
        await _wait_for_condition(
            pilot,
            lambda: screen.focused is highlights,
            message=lambda: f"Tab from Analysis landed on {screen.focused!r}",
        )
        await _settle_paint(screen, pilot)
        style = _painted_style(host, highlights, "Highlights")
        assert style is not None and not style.underline, (theme, style)


# --- TASK-34000.32 (S-16, AC#8): the 80x24 label census ---------------------

#: The Library surfaces the census reads: the Library screen's content.
#: Not only the rail and canvas: a Reader route replaces both with the
#: browse-reader shell (``#library-browse-reader-shell``), and the Notes
#: source strip ("Library notes | Folder files") sits beside the shell grid.
#: The nav bar's clip-ghosts are intentional (task-3200) and the footer is
#: not a Library label; both sit outside ``#screen-content``.
LIBRARY_ROOTS = ("screen-content",)

#: Cuts the census found (Step 2, 2026-12-12, on 0590ba068b) in widgets an
#: open PR owns. Each entry maps the census line, verbatim, to its owner: the
#: PR number and its finding. They are filed as follow-ups, not fixed here.
#:
#: Subset semantics (coordinator ruling, 2026-12-12): a route fails on any cut
#: its owned set does not name, but an owned cut that no longer appears passes
#: -- its owner merged first. An exact match would fail this PR whenever the
#: merge queue rebases it over #4085 or #4028.
#: ``test_every_owned_cut_names_its_open_pr`` keeps the sets from becoming an
#: unattributed allowlist.
#:
#: Nothing prunes an entry automatically, and if this PR merges first, no
#: rebase of ours ever will. Each entry leaves by hand, under a follow-up task
#: that names it (review minor 3):
#: - IMPORT_CUTS_OWNED_BY_PR_4085, "Input#library-ingest-title: 'Defaults to
#:   source name' painted 'Defaults to source'": remove when #4085 merges.
#: - LANDING_CUTS_OWNED_BY_PR_4028, "Button#library-hub-step-use: 'Use it in
#:   Console' painted 'Use it in Consol'": remove when #4028 merges.
#:
#: Pre-flight ruling P8: open PR #4085 owns the Import view.
IMPORT_CUTS_OWNED_BY_PR_4085: dict[str, str] = {
    "Input#library-ingest-title: 'Defaults to source name' painted 'Defaults to source'": (
        "#4085 TASK-34000.33 (polish-2a): owns the Import view and pins this placeholder"
    ),
}

#: The Starter landing's Get started steps: #4028 owns them, and the brief's
#: R-grid there is dropped because it would conflict. The rail heading's
#: 'Navigati…' is not owned: #4026's "Collapse" -> "Hide" alone still paints
#: it cut at 80x24 Starter (measured 2026-12-12), so this PR gives the
#: heading its full text as a tooltip (coordinator ruling, 2026-12-12).
LANDING_CUTS_OWNED_BY_PR_4028: dict[str, str] = {
    "Button#library-hub-step-use: 'Use it in Console' painted 'Use it in Consol'": (
        "#4028 LIB-22: #library-hub-steps.is-narrow stacks the steps below 52 cells"
    ),
}

#: The owned set each route reads. Every route test and the self-check read
#: this one mapping (review minor 2), so no set can excuse a cut unchecked.
OWNED_CUTS_BY_ROUTE: dict[str, dict[str, str]] = {
    "landing": LANDING_CUTS_OWNED_BY_PR_4028,
    "import": IMPORT_CUTS_OWNED_BY_PR_4085,
    "import, title in view": IMPORT_CUTS_OWNED_BY_PR_4085,
}

_OWNER = re.compile(r"#(\d{4,}) \S")


def _unowned_cuts(found: dict[str, list[str]]) -> str:
    """Each route's cuts that its owned set does not name (subset semantics),
    one ``route: cut`` line each; empty when every cut is owned."""
    return "\n".join(
        f"{route}: {cut}"
        for route, cuts in found.items()
        for cut in cuts
        if cut not in OWNED_CUTS_BY_ROUTE.get(route, {})
    )


def test_every_owned_cut_names_its_open_pr():
    """Every set a route reads is a module set named for its PRs
    (``*_OWNED_BY_PR_<n>``), and each entry is a census line whose owner opens
    with one of those PR numbers (``#NNNN``) and then names its finding --
    never a bare string a route may show."""
    names = {id(value): name for name, value in globals().items() if name.isupper()}
    for route, owned in OWNED_CUTS_BY_ROUTE.items():
        name = names.get(id(owned), "")
        named = re.fullmatch(r"\w+_OWNED_BY_PR_(\d+(?:_\d+)*)", name)
        assert named, (route, name)
        for cut, owner in owned.items():
            owner_pr = _OWNER.match(owner)
            assert owner_pr, (cut, owner)
            assert owner_pr.group(1) in named.group(1).split("_"), (name, owner)
            assert re.fullmatch(r"\w+#[\w-]+: '.+' painted '.*'", cut), cut
    assert not _OWNER.match("TASK-34000.33 owns the Import view")
    assert not _OWNER.match("#4085")  # a number with no finding


def _full_text(widget) -> tuple[str, str]:
    """``(whole, label)``: the text ``widget`` paints when nothing is cut, and
    the label text a tooltip must name.

    They differ only for a Checkbox or RadioButton (review minor 1): a toggle
    is a ``Static`` composed with no content -- its label lives on
    ``.label`` and it paints its glyph first -- so its content read as "" and
    the census skipped it.
    """
    if isinstance(widget, (Checkbox, RadioButton)):
        return widget.render().plain, str(widget.label)
    if isinstance(widget, Input):
        text = "" if widget.value else str(widget.placeholder or "")
        return text, text
    if isinstance(widget, Button):
        return str(widget.label), str(widget.label)
    text = str(getattr(getattr(widget, "visual", None), "plain", "") or "")
    return text, text


def _norm(text: str) -> str:
    return " ".join(str(text).split())


def _in_roots(widget, roots) -> bool:
    if not roots:
        return True
    return any(str(node.id or "") in roots for node in widget.ancestors_with_self)


def census(screen, *, roots=LIBRARY_ROOTS) -> tuple[list[str], set[str]]:
    """Every single-line label painted short of its text without an ellipsis
    whose tooltip holds the full text (AC#8), plus what was examined.

    An ellipsis passes only with the label's EXACT full text as its tooltip:
    no tooltip, or a tooltip that describes instead of naming the text (the
    Get started steps' kind), is a cut.

    Returns:
        ``(cuts, seen)``: one line per cut, and the ``#id`` and the text of
        every label examined -- so a route test can prove the census looked
        at something (a census of nothing passes vacuously).
    """
    from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar

    strips = list(screen._compositor.render_strips())
    cuts: list[str] = []
    seen: set[str] = set()
    for widget, (_region, clip) in screen._compositor.visible_widgets.items():
        if not isinstance(widget, (Button, Input, Static)) or not _in_roots(widget, roots):
            continue
        if any(isinstance(node, MainNavigationBar) for node in widget.ancestors_with_self):
            continue
        content = widget.content_region
        if content.height != 1:
            continue  # a wrapping block, not a single-line label
        full, label = (_norm(text) for text in _full_text(widget))
        box = content.intersection(clip)
        if not full or box.height != 1 or box.width <= 0:
            continue
        seen.add(label)
        if widget.id:
            seen.add(f"#{widget.id}")
        painted = _norm(strips[box.y].crop(box.x, box.right).text)
        if painted == full:
            continue
        if painted.endswith("…") and _norm(str(widget.tooltip or "")) == label:
            continue
        stem = painted.rstrip("…").rstrip()
        if stem and full.startswith(stem):
            cuts.append(
                f"{type(widget).__name__}#{widget.id or '?'}: {full!r} painted {painted!r}"
            )
    return cuts, seen


def offpane_buttons(screen, *, roots=LIBRARY_ROOTS) -> list[str]:
    """Buttons laid out wholly past their row's right edge: not painted at
    all, so ``census`` cannot see them (the S-16 "Info and More
    off-screen" shape). A row below the fold is not this; a row is."""
    visible = screen._compositor.visible_widgets
    off: list[str] = []
    for button in screen.query(Button):
        parent = button.parent
        if button in visible or parent not in visible or not _in_roots(button, roots):
            continue
        if not button.display or button.styles.visibility == "hidden":
            continue
        row, pane = button.region, parent.content_region
        if row.y >= pane.y and row.bottom <= pane.bottom and row.x >= pane.right:
            off.append(f"Button#{button.id or '?'}: {str(button.label)!r} off its row")
    return off


async def _wait_for_painted(screen, pilot, selector: str) -> None:
    """Wait until ``selector`` is laid out on screen, not merely mounted
    (``_wait_for_selector`` waits for the DOM only)."""
    await _wait_for_condition(
        pilot,
        lambda: any(
            widget in screen._compositor.visible_widgets and widget.region.width > 0
            for widget in screen.query(selector)
        ),
        message=lambda: f"{selector} never painted: {[w.region for w in screen.query(selector)]}",
    )


#: Each Reader mode's own body. ``_compose_active_body`` composes only the
#: active mode's; Read's ``#library-media-reader-mode-read`` wraps just the
#: image preview, and its text body is the sibling below.
MODE_BODIES = {
    "read": "#library-media-viewer-content",
    "analysis": "#library-media-reader-mode-analysis",
    "highlights": "#library-media-reader-mode-highlights",
    "info": "#library-media-reader-mode-info",
}


async def _wait_for_mode_body(host, screen, pilot, mode: str) -> None:
    """The named mode's own body is on screen with text (re-review).

    Both toolbars, and so every ``reader {mode}`` pin, are composed in every
    mode, and the mode state flips before the viewer rebuilds: without this
    a mode whose body composed nothing, or a frame still showing the
    previous mode, passed. Only the active mode's body is ever composed, so
    its body painted with text is that mode's frame.
    """
    await _wait_for_active_mode(screen, pilot, mode)
    selector = MODE_BODIES[mode]
    await _wait_for_painted(screen, pilot, selector)
    await _wait_for_condition(
        pilot,
        lambda: any(_painted(host, body.region).strip() for body in screen.query(selector)),
        message=lambda: f"{selector} is painted blank",
    )


async def _route(
    screen,
    pilot,
    found: dict,
    name: str,
    *,
    pane: str,
    must_see: tuple[str, ...],
    roots=LIBRARY_ROOTS,
) -> None:
    """Census one settled route, and prove it examined the route's own pane.

    Review I1: the rail, the header line and the Notes source strip paint on
    every Library route, so labels there prove nothing about this one -- a
    route with a blank pane passed on them alone. Every ``must_see`` id must
    have been examined, and must sit under ``#pane``, the route's own pane.
    """
    assert must_see, f"{name}: a route must name what it examined"
    await _settle_paint(screen, pilot)
    cuts, seen = census(screen, roots=roots)
    for selector in must_see:
        assert selector in seen, (
            f"{name}: the census never examined {selector} ({sorted(seen)[:12]})"
        )
        owners = [node.id for node in screen.query_one(selector).ancestors_with_self]
        assert pane in owners, f"{name}: {selector} is not in #{pane} ({owners})"
    found[name] = cuts + offpane_buttons(screen, roots=roots)


class _CutProbe(App[None]):
    """A census that cannot fail proves nothing: these seven must read
    cut / ok / cut / cut / cut / ok / cut."""

    CSS = """
    #probe-row { width: 12; height: 1; }
    #probe-row Button { width: auto; min-width: 0; }
    .probe-ellipsis { width: 12; text-wrap: nowrap; text-overflow: ellipsis; }
    #probe-check-cut, #probe-radio-cut { width: 16; }
    """

    def compose(self) -> ComposeResult:
        with Horizontal(id="probe-row"):
            yield Button("Use it in Console", id="probe-cut", compact=True)
        ok = Static("A sentence too long for twelve cells", id="probe-ok", classes="probe-ellipsis")
        ok.tooltip = "A sentence too long for twelve cells"
        yield ok
        yield Static("Another sentence far too long", id="probe-bare", classes="probe-ellipsis")
        described = Static("Navigation of the Library", id="probe-described", classes="probe-ellipsis")
        described.tooltip = "Browse, create and import"  # a description, not the text
        yield described
        # Review minor 1: a toggle's label is on ``.label``, its glyph first.
        yield Checkbox("Obsidian vault", id="probe-check-cut")
        yield Checkbox("On", id="probe-check-ok")
        yield RadioButton("Notes to folder only", id="probe-radio-cut")


async def test_the_census_sees_a_cut_and_accepts_an_honest_ellipsis():
    app = _CutProbe()
    async with app.run_test(size=(40, 18)) as pilot:
        await _settle_paint(app.screen, pilot)
        cuts, seen = census(app.screen, roots=())
        found = "\n".join(cuts + offpane_buttons(app.screen, roots=()))
    probes = {
        "#probe-ok", "#probe-bare", "#probe-described",
        "#probe-check-cut", "#probe-check-ok", "#probe-radio-cut",
    }
    assert probes | {"Obsidian vault", "On", "Notes to folder only"} <= seen, seen
    assert "probe-cut" in found, found
    assert "probe-bare" in found, found  # an ellipsis with no tooltip is a cut
    assert "probe-described" in found, found  # the tooltip must be the full text
    assert "probe-check-cut" in found, found  # a toggle is read by its label
    assert "probe-radio-cut" in found, found  # a RadioButton, the same way
    assert "probe-ok" not in found, found
    assert "probe-check-ok" not in found, found  # its glyph is not a cut


def _census_host(*, media=None):
    app = _build_test_app()
    app.library_new_profile_admission = False
    _seed_conversations(app, [], media=media if media is not None else _two_media_items())
    return LibraryProductionCSSHarness(app)


async def test_media_list_reader_and_select_have_no_cut_label():
    host = _census_host()
    found: dict[str, list[str]] = {}
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        screen.query_one("#library-row-browse-media", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-row-1")
        await _route(
            screen, pilot, found, "media list", pane="library-media-canvas",
            # Review minor 4: the filter and sort the review quoted cut.
            must_see=("#library-media-select-toggle", "#library-media-filter", "#library-media-sort"),
        )
        await _open_reader(screen, pilot)
        for mode, _label in MODES:
            screen.query_one(f"#library-media-reader-select-{mode}", Button).press()
            await _wait_for_condition(
                pilot,
                lambda mode=mode: screen._media_state.reader_session.mode == mode,
                message=f"{mode} never selected",
            )
            await _wait_for_mode_body(host, screen, pilot, mode)
            await _route(
                screen, pilot, found, f"reader {mode}", pane="library-media-viewer",
                must_see=("#library-media-reader-find", f"#library-media-reader-select-{mode}"),
            )
        screen.query_one("#library-media-reader-more", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
        await _route(
            screen, pilot, found, "reader More", pane="library-media-viewer",
            must_see=("#library-media-edit",),
        )
        screen.query_one("#library-media-back", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-select-toggle")
        screen.query_one("#library-media-select-toggle", Button).press()
        await _wait_for_selector(screen, pilot, "#library-media-select-all")
        screen.query_one("#library-media-row-0", Button).press()
        await _wait_for_condition(
            pilot,
            lambda: screen._media_state.row_selection.count == 1,
            message="the row never joined the selection",
        )
        await _route(
            screen, pilot, found, "media select", pane="library-media-canvas",
            must_see=("#library-media-select-all",),
        )
    unowned = _unowned_cuts(found)
    assert not unowned, unowned


async def test_landing_notes_folder_files_and_import_have_no_cut_label():
    found: dict[str, list[str]] = {}
    # Get started shows only for a Starter profile: six empty evidence
    # owners settle it, as ``test_library_starter_production_geometry_and_
    # focus_order`` reaches it. A seeded profile with no rail lifecycle opens
    # GRADUATED, with a counts line instead of the steps.
    gates = _LibraryEvidenceGates()
    starter = LibraryProductionCSSHarness(_new_library_onboarding_app(gates))
    try:
        async with starter.run_test(size=(80, 24)) as pilot:
            screen = starter.screen_stack[-1]
            await _wait_for_evidence_round(pilot, gates)
            gates.release_round(0)
            await _wait_for_condition(
                pilot,
                lambda: screen._library_lifecycle is LibraryLifecycle.STARTER
                and screen._library_onboarding_status is LibraryEvidenceStatus.SETTLED,
                message="six empty evidence owners did not settle Starter",
            )
            await _wait_for_selector(screen, pilot, "#library-hub-step-use")
            await _route(
                screen, pilot, found, "landing", pane="library-landing-canvas",
                must_see=("#library-hub-step-import", "#library-hub-step-use"),
            )
    finally:
        gates.release_all()

    host = _census_host(media=[])
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        await _wait_for_selector(screen, pilot, "#library-notes-source-files")
        # The source strip (#library-notes-source-files) paints on Folder files
        # too, so it proves nothing about the list (review I1).
        await _route(
            screen, pilot, found, "notes list", pane="library-notes-canvas",
            must_see=("#library-notes-header", "#library-notes-add-from-files"),
        )
        screen.query_one("#library-notes-source-files", Button).press()
        # Review I1: ``_file_notes_active()`` is state, not paint, and this
        # route had no ``must_see`` -- a blank workspace passed on the rail.
        # With no folder linked, 80x24 paints the unlinked empty state; the
        # navigator (#file-notes-new, #file-notes-search) is mounted unpainted.
        await _wait_for_painted(screen, pilot, "#file-notes-empty-choose")
        await _route(
            screen, pilot, found, "folder files", pane="library-file-notes-workspace",
            must_see=("#file-notes-unlinked-title", "#file-notes-empty-choose"),
        )
        await screen._select_library_rail_row(LIBRARY_ROW_INGEST_MEDIA)
        title = await _wait_for_selector(screen, pilot, "#library-ingest-title")
        await _route(
            screen, pilot, found, "import", pane="library-ingest-canvas",
            must_see=("#library-ingest-path",),
        )
        # The metadata row sits below the fold at 80x24; the census reads
        # only what is painted, so bring the title into view (setup).
        title.scroll_visible(animate=False, immediate=True)
        await _route(
            screen, pilot, found, "import, title in view", pane="library-ingest-canvas",
            must_see=("#library-ingest-title",),
        )
    # One assert over every route, so a failure names each route's unowned
    # cuts at once. Owned cuts pass whether or not they still appear.
    unowned = _unowned_cuts(found)
    assert not unowned, unowned


#: The sync setup canvas's width at 80x24, measured in-app by
#: ``test_sync_setup_canvas_width_at_80x24_is_the_hosted_width``. The
#: configure census hosts the canvas at this width because the in-app path to
#: its configure phase needs a live sync runtime. At 80x24 the setup paints
#: in the note work pane, not in ``#library-canvas`` (hidden, 0x0, then);
#: "Add from files…" opens the same canvas in its chooser phase, at the same
#: width.
SYNC_SETUP_CANVAS_WIDTH_80 = 70


async def test_sync_setup_canvas_width_at_80x24_is_the_hosted_width():
    host = _census_host()
    async with host.run_test(size=(80, 24)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
        add = await _wait_for_selector(screen, pilot, "#library-notes-add-from-files")
        await _terminal_click(host, pilot, add)
        await _wait_for_selector(screen, pilot, "#library-notes-lasting-add-canvas")
        await _settle_paint(screen, pilot)
        width = screen.query_one("#library-notes-lasting-add-canvas").content_region.width
    assert width == SYNC_SETUP_CANVAS_WIDTH_80, width


async def test_sync_setup_configure_has_no_cut_label_at_the_80x24_canvas_width():
    from tldw_chatbook.Library.library_notes_lasting_sync_state import (
        initial_lasting_sync_snapshot,
    )
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
    from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
        LibraryNotesAddFromFilesCanvas,
    )
    from tldw_chatbook.app import TldwCli

    snapshot = replace(initial_lasting_sync_snapshot(lasting_available=True), phase="configure")

    class _Host(App[None]):
        CSS_PATH = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

        def compose(self) -> ComposeResult:
            yield LibraryNotesAddFromFilesCanvas(snapshot, id="library-notes-lasting-add-canvas")

    app = _Host()
    found: dict[str, list[str]] = {}
    async with app.run_test(size=(SYNC_SETUP_CANVAS_WIDTH_80, 24)) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: bool(app.screen.query("#notes-sync-destination-server")),
            message="the configure phase never composed",
        )
        await _route(
            app.screen, pilot, found, "sync setup", pane="library-notes-lasting-add-canvas",
            # Review minor 4: the direction row the review quoted cut.
            must_see=("#notes-sync-destination-server", "#notes-sync-direction-notes-to-folder"),
            roots=(),
        )
    unowned = _unowned_cuts(found)
    assert not unowned, unowned


async def test_the_recovery_dialog_has_no_cut_label_at_60x24():
    """Ruling R5's recovery-dialog route, at 60x24: the dialog itself.

    S-16's 'Review recovered pa' was not this dialog. It was the Folder files
    link-row Button "Review recovered pairing…", which TASK-36513 retired
    (relabelled "Review…" with a tooltip, ``min-width: 0``, and shown only
    while a pairing is pending). The dialog's heading wraps (``height: auto``).
    """
    from tldw_chatbook.Notes.recovery_review import NotesRecoveryReview
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
    from tldw_chatbook.Widgets.Library.notes_recovery_dialog import NotesRecoveryDialog
    from tldw_chatbook.app import TldwCli

    async def approve(_review: object) -> None:
        raise AssertionError("approval was not requested")

    review = NotesRecoveryReview("file_notes", "fixture", Path("/tmp"), (("note.md", "retained"),), (), ())

    class _Host(App[None]):
        CSS_PATH = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

        def on_mount(self) -> None:
            self.push_screen(NotesRecoveryDialog(review, current=lambda: True, approve=approve))

    app = _Host()
    found: dict[str, list[str]] = {}
    async with app.run_test(size=(60, 24)) as pilot:
        await _wait_for_condition(
            pilot,
            lambda: bool(app.screen.query("#notes-recovery-dialog")),
            message="the recovery dialog never opened",
        )
        await _route(
            app.screen, pilot, found, "recovery dialog", pane="notes-recovery-dialog",
            must_see=("#notes-recovery-close",), roots=("notes-recovery-dialog",),
        )
    unowned = _unowned_cuts(found)
    assert not unowned, unowned
