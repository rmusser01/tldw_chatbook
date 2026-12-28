"""Exercise each affected preset across its complete configured startup interval."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from textual.content import Content
from textual.style import Style
from textual.visual import RenderOptions

from tldw_chatbook.UI.Splash_Screens import EFFECTS_REGISTRY, load_all_effects
from tldw_chatbook.UI.Splash_Screens.base_effect import BaseEffect, SplashFrame
from tldw_chatbook.UI.Splash_Screens.card_definitions import get_all_card_definitions


@pytest.mark.parametrize(
    "card_name",
    [
        "world_map",
        "typewriter_news",
        "cyberpunk_glitch",
        "hypno_swirl",
        "phonebooths",
        "deep_dream",
        "quantum_tunnel",
        "emoji_face",
        "bookshelf_browser",
    ],
)
@pytest.mark.parametrize(("width", "height"), [(80, 24), (60, 18)])
def test_registered_card_keeps_animating_for_seven_seconds(card_name, width, height):
    load_all_effects()
    card = get_all_card_definitions()[card_name]
    host = SimpleNamespace(
        width=width,
        height=height,
        progress=0.25,
        progress_text="Loading",
        app=SimpleNamespace(),
    )
    previous_random = random.getstate()
    try:
        random.seed(134)
        with patch("time.time", return_value=100.0):
            effect = EFFECTS_REGISTRY[card["effect"]](
                host, width=width, height=height, **card
            )
            first = None
            changed = False
            for tick in range(1, 141):
                effect.start_time = (
                    100.0 - (1 if effect.FRAME_DELTA_CLOCK else tick) * 0.05
                )
                frame = effect.update()
                assert frame, f"{card_name} produced no frame at tick {tick}"
                rendered = Content.from_markup(frame)
                assert rendered.plain.strip(), (card_name, tick)
                if first is None:
                    first = frame
                changed |= first != frame
            assert changed
    finally:
        random.setstate(previous_random)


def test_grid_preserves_literal_brackets_and_backslash_next_to_styles():
    effect = BaseEffect(None)
    row = ["[", "X", "]", "\\", "["]
    parsed = Content.from_markup(
        effect._grid_to_string([row], [["bold red", None, None, "blue", "green"]])
    )
    assert parsed.plain == "".join(row)
    assert parsed.spans[0].start == 0 and parsed.spans[0].end >= 1


def _frame(card_name, width, height, ticks=40):
    """The card's frame after ``ticks`` intervals of its own clock."""
    load_all_effects()
    card = get_all_card_definitions()[card_name]
    host = SimpleNamespace(
        width=width, height=height, progress=0.25, progress_text="Loading"
    )
    previous_random = random.getstate()
    try:
        random.seed(134)
        with patch("time.time", return_value=100.0) as clock:
            effect = EFFECTS_REGISTRY[card["effect"]](
                host, width=width, height=height, **card
            )
            for tick in range(1, ticks + 1):
                clock.return_value = 100.0 + tick * 0.05
                effect.start_time = 100.0
                frame = effect.update()
            return frame
    finally:
        random.setstate(previous_random)


def _get_style(style):
    """Resolve a style as ``Widget._get_style`` does: unknown names are plain."""
    try:
        return Style.parse(style)
    except Exception:
        return Style.null()


# The two alignment rules css/features/_splash.tcss gives #splash-display.
_OPTIONS = RenderOptions(
    _get_style, {"text_align": "center", "content_align": ("center", "middle")}
)


# Not the null style: a wrong pad colour or base must show.
_BASE_STYLE = Style.parse("white on blue")


def _cells(content, width, height):
    """Every painted cell as (character, style without selection offsets)."""
    return [
        [
            (
                char,
                segment.style.without_color,
                segment.style.color,
                segment.style.bgcolor,
            )
            for segment in strip
            for char in segment.text
        ]
        for strip in content.render_strips(width, height, _BASE_STYLE, _OPTIONS)
    ]


@pytest.mark.parametrize(("width", "height"), [(100, 32), (235, 60)])
@pytest.mark.parametrize(
    "card_name",
    [
        "digital_rain",
        "sound_bars",
        "raindrops_pond",
        "spotlight_reveal",
        "maze_generator",
        "ant_colony",
        "binary_matrix",
        "data_stream",
        "doom_fire",
    ],
)
def test_dense_card_frame_is_cheap_to_paint(card_name, width, height):
    """TASK-50171: a dense frame must need no markup parse and few styles.

    Both costs ran on the UI thread once per cell. Counted, not timed: a parsed
    frame has nothing left to parse, and Textual's per-style colour and ANSI
    caches only work when segments share styles.
    """
    frame = _frame(card_name, width, height)
    assert isinstance(frame, SplashFrame), "frame would be parsed as markup"
    strips = frame.render_strips(width, height, Style(), _OPTIONS)
    segments = [segment for strip in strips for segment in strip]
    assert len({segment.style for segment in segments}) <= 40
    assert [strip.text.strip() for strip in strips] == [
        line.strip() for line in frame.plain.split("\n")
    ]


@pytest.mark.parametrize("height", [32, 20])
@pytest.mark.parametrize("width", [100, 101, 131, 60])
def test_shared_style_frame_paints_the_same_cells_as_content(width, height):
    """In a box it fills, one it is centred in, one too narrow, and one too short."""
    frame = _frame("digital_rain", 100, 32)
    plain = Content(frame.plain, spans=frame.spans)
    assert _cells(frame, width, height) == _cells(plain, width, height)


@pytest.mark.parametrize("rows", [["\ta", "\tb"], ["～", "ab"], ["abc", "a"], ["", ""]])
def test_frame_the_fast_path_cannot_measure_is_laid_out_by_content(rows):
    frame = SplashFrame("\n".join(rows))
    assert _cells(frame, 20, 5) == _cells(Content(frame.plain), 20, 5)


@pytest.mark.parametrize(
    ("row", "styles"),
    [
        (["\t", "～"], [None, None]),
        (["👨", "\u200d", "👨", "～"], ["red", "red", "blue", "blue"]),
    ],
    ids=["tab", "joined_emoji"],
)
def test_wide_and_zero_width_characters_do_not_cancel_out(row, styles):
    """Each row measures one cell per character in total, but not one by one."""
    frame = BaseEffect(None)._grid_to_string([row], [styles])
    assert _cells(frame, 20, 1) == _cells(
        Content(frame.plain, spans=frame.spans), 20, 1
    )


def test_control_code_in_a_cell_does_not_move_the_styles():
    """Content drops the code, so a span measured with it styled the next cell."""
    frame = BaseEffect(None)._grid_to_string(
        [["\x08", "b", "c"], ["a", "d", "\x07"]], [[None, "red", None], [None] * 3]
    )
    assert frame.plain == "bc\nad"
    assert [(span.start, span.end, span.style) for span in frame.spans] == [
        (0, 1, "red")
    ]


def test_frames_that_differ_only_in_style_are_not_equal():
    """The splash driver skips a frame equal to the last one it painted."""
    effect = BaseEffect(None)
    red = effect._grid_to_string([["X"]], [["red"]])
    assert red != effect._grid_to_string([["X"]], [["blue"]])
    assert red == effect._grid_to_string([["X"]], [["red"]])


def test_backslash_in_the_art_keeps_its_style_and_prints_no_markup():
    effect = BaseEffect(None)
    frame = effect._grid_to_string([["\\", "X"]], [["red", "blue"]])
    assert [(span.start, span.end, span.style) for span in frame.spans] == [
        (0, 1, "red"),
        (1, 2, "blue"),
    ]
    assert "[/" not in _frame("spotlight_reveal", 100, 32).plain
