"""Unit tests and headless real-TldwCli Feature Map proof checks (TASK-45708)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_strip_remote_fonts_drops_cdnjs_and_keeps_local() -> None:
    from scripts.feature_map_runtime import strip_remote_fonts

    svg = (
        '@font-face { src: local("Fira Code"), '
        'url("https://cdnjs.cloudflare.com/ajax/libs/fira/fira.woff2") format("woff2"); }'
    )
    cleaned = strip_remote_fonts(svg)
    assert "cdnjs.cloudflare.com" not in cleaned
    assert 'local("Fira Code")' in cleaned


def test_evaluate_visual_invariants_flags_broken_text_repr_screen_and_landmarks() -> None:
    from scripts.feature_map_runtime import evaluate_visual_invariants

    good_state = {
        "screen_class": "ChatScreen",
        "landmarks": {
            "#console-native-composer": {
                "found": True,
                "visible": True,
                "display": True,
                "region": {"x": 1, "y": 40, "width": 200, "height": 5},
            }
        },
    }
    assert (
        evaluate_visual_invariants(
            "Console ready to send",
            good_state,
            expected_screen="ChatScreen",
            required_selectors=("#console-native-composer",),
            required_text=("console",),
        )
        == []
    )

    bad_failures = evaluate_visual_invariants(
        "Traceback (most recent call last): <Widget object at 0x1234abcd>",
        {
            "screen_class": "WrongScreen",
            "landmarks": {
                "#console-native-composer": {
                    "found": True,
                    "visible": True,
                    "display": True,
                    "region": {"x": 0, "y": 0, "width": 0, "height": 0},
                },
                "#missing-landmark": {
                    "found": False,
                    "visible": False,
                    "display": False,
                    "region": None,
                },
            },
        },
        expected_screen="ChatScreen",
        required_selectors=("#console-native-composer", "#missing-landmark"),
        required_text=("expected-copy",),
    )
    joined = "\n".join(bad_failures)
    assert "Traceback" in joined
    assert "object repr" in joined.lower()
    assert "WrongScreen" in joined
    assert "#console-native-composer" in joined
    assert "#missing-landmark" in joined
    assert "expected-copy" in joined


def test_capture_user_guide_preserves_public_exports_and_targets() -> None:
    from scripts import capture_user_guide as guide

    for name in ("strip_remote_fonts", "write_guide_svg", "guide_gateway", "TARGETS", "IMAGES", "SIZE"):
        assert hasattr(guide, name), f"capture_user_guide missing {name}"
    assert set(guide.TARGETS) == {
        "search-rag",
        "file-notes",
        "watchlists-workflow",
        "plugins",
    }
