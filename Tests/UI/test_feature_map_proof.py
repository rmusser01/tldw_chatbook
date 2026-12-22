"""Unit tests and headless real-TldwCli Feature Map proof checks (TASK-45708).

Fast unit tests in this module are enrolled in ``scripts/ui_pr_gate_census.txt``;
the 8-subprocess ``test_feature_map_core_destination_proof`` nodes stay outside
``ui-fast-lane`` for shard-budget reasons (~3 min total) and run on changed-PR
``dev-light`` / nightly lanes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.feature_map import CORE_DESTINATION_JOURNEYS, run_journeys_cli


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
    import json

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
    # Laid out at full size, but wholly below a 52-row screen.
    offscreen = json.loads(json.dumps(good_state))
    offscreen["viewport"] = {"width": 235, "height": 52}
    offscreen["landmarks"]["#console-native-composer"]["region"]["y"] = 52
    assert evaluate_visual_invariants(
        "Console ready to send",
        offscreen,
        expected_screen="ChatScreen",
        required_selectors=("#console-native-composer",),
    ) == [
        "required landmark is off screen: #console-native-composer "
        "({'x': 1, 'y': 52, 'width': 200, 'height': 5})"
    ]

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


def test_feature_map_registry_and_list_cli_json() -> None:
    import io
    import json
    from contextlib import redirect_stdout
    from scripts import feature_map

    expected_core = {
        "home",
        "console",
        "library",
        "personas",
        "watchlists",
        "settings-tools",
        "study",
        "plugins",
    }
    assert expected_core <= set(feature_map.JOURNEYS)
    assert set(feature_map.CORE_DESTINATION_JOURNEYS) == expected_core
    for jid, journey in feature_map.JOURNEYS.items():
        assert journey.journey_id == jid
        assert journey.expected_screen
        assert journey.required_selectors

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = feature_map.main(["--list", "--json"])
    assert rc == 0
    payload = json.loads(buf.getvalue())
    assert payload["schema_version"] == 1
    listed_ids = {item["journey_id"] for item in payload["journeys"]}
    assert expected_core <= listed_ids


def test_parse_size_validation() -> None:
    from scripts.feature_map import parse_size

    assert parse_size("235x52") == (235, 52)
    assert parse_size("120X40") == (120, 40)
    with pytest.raises(ValueError):
        parse_size("bad")
    with pytest.raises(ValueError):
        parse_size("0x52")


def test_run_journeys_cli_unlinks_stale_artifacts_before_spawn(
    tmp_path: Path, monkeypatch: object
) -> None:
    import json
    import subprocess
    from scripts import feature_map

    journey_dir = tmp_path / "home"
    journey_dir.mkdir(parents=True)
    stale_proof = journey_dir / "proof.json"
    stale_svg = journey_dir / "frame.svg"
    stale_txt = journey_dir / "frame.txt"
    stale_summary = tmp_path / "summary.json"
    stale_summary.write_text('{"all_passed": true}', encoding="utf-8")
    stale_proof.write_text(
        json.dumps({"journey_id": "home", "passed": True, "failures": []}),
        encoding="utf-8",
    )
    stale_svg.write_text("<svg>stale</svg>", encoding="utf-8")
    stale_txt.write_text("stale frame", encoding="utf-8")

    observed_during_spawn: dict[str, bool] = {}

    def fake_subprocess_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        observed_during_spawn["proof_exists"] = stale_proof.exists()
        observed_during_spawn["svg_exists"] = stale_svg.exists()
        observed_during_spawn["txt_exists"] = stale_txt.exists()
        observed_during_spawn["summary_exists"] = stale_summary.exists()
        return subprocess.CompletedProcess(
            args=["python"], returncode=1, stdout="", stderr="simulated crash"
        )

    monkeypatch.setattr(feature_map.subprocess, "run", fake_subprocess_run)  # type: ignore[attr-defined]
    summary = feature_map.run_journeys_cli(["home"], out_dir=tmp_path)

    assert observed_during_spawn == {
        "proof_exists": False,
        "svg_exists": False,
        "txt_exists": False,
        "summary_exists": False,
    }
    assert summary["all_passed"] is False
    assert summary["failed"] == 1
    entry = summary["journeys"][0]
    assert entry["passed"] is False
    assert "without writing proof.json" in entry["failures"][0]
    assert "simulated crash" in entry["failures"][0]


def test_run_journeys_cli_handles_corrupt_proof_json_without_aborting_batch(
    tmp_path: Path, monkeypatch: object
) -> None:
    import subprocess
    from scripts import feature_map

    calls: list[str] = []
    child_temp_dirs: list[Path] = []

    def fake_subprocess_run(
        cmd: list[str], *, env: dict[str, str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        jid = cmd[cmd.index("--_run-one") + 1]
        calls.append(jid)
        child_temp_dirs.append(Path(env["TMPDIR"]))
        if jid == "library":
            # A killed child cannot remove its own profile.
            (child_temp_dirs[-1] / "profile").mkdir()
            raise subprocess.TimeoutExpired(cmd, 90.0, stderr=b"stuck opening Library")
        jdir = tmp_path / jid
        jdir.mkdir(parents=True, exist_ok=True)
        if jid == "home":
            (jdir / "proof.json").write_text("{truncated", encoding="utf-8")
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="oom")
        (jdir / "proof.json").write_text(
            '{"journey_id": "console", "passed": true, "failures": []}',
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(feature_map.subprocess, "run", fake_subprocess_run)  # type: ignore[attr-defined]
    summary = feature_map.run_journeys_cli(["home", "library", "console"], out_dir=tmp_path)

    assert calls == ["home", "library", "console"]
    assert summary["total"] == 3
    assert summary["failed"] == 2
    assert summary["passed"] == 1
    assert "corrupt proof.json" in summary["journeys"][0]["failures"][0]
    assert summary["journeys"][1]["failures"] == [
        "timed out after 90.0s: stuck opening Library"
    ]
    assert summary["journeys"][2]["passed"] is True
    assert not any(directory.exists() for directory in child_temp_dirs)


def test_run_single_journey_capture_error_never_masks_drive_exception(
    tmp_path: Path, monkeypatch: object
) -> None:
    import json
    from contextlib import asynccontextmanager
    from scripts import feature_map
    from Tests import real_profile_guard

    # run_single_journey drains the guard; in this process that would hide
    # another test's refusals from the session-end check.
    monkeypatch.setattr(real_profile_guard, "take_violations", list)  # type: ignore[attr-defined]

    @asynccontextmanager
    async def fake_boot(**_kwargs: object):
        yield object(), object()

    async def boom_drive(_app: object, _pilot: object) -> dict[str, object]:
        raise RuntimeError("primary drive failure")

    def boom_capture(*_args: object, **_kwargs: object):
        raise AttributeError("partial teardown capture crash")

    def ok_state(*_args: object, **_kwargs: object) -> dict[str, object]:
        return {"screen_class": "HomeScreen", "landmarks": {}}

    from dataclasses import replace

    journey = replace(
        feature_map.JOURNEYS["home"],
        required_selectors=(),
        required_text=(),
        drive=boom_drive,
    )
    monkeypatch.setattr(feature_map, "JOURNEYS", {"home": journey})  # type: ignore[attr-defined]
    monkeypatch.setattr(feature_map, "isolate_profile", lambda _p: None)  # type: ignore[attr-defined]
    monkeypatch.setattr(feature_map, "boot_real_app", fake_boot)  # type: ignore[attr-defined]
    monkeypatch.setattr(feature_map, "capture_frame", boom_capture)  # type: ignore[attr-defined]
    monkeypatch.setattr(feature_map, "inspect_screen_state", ok_state)  # type: ignore[attr-defined]

    rc = feature_map.run_single_journey("home", out_dir=tmp_path)
    assert rc == 1
    proof = json.loads((tmp_path / "home" / "proof.json").read_text(encoding="utf-8"))
    joined = "\n".join(proof["failures"])
    assert "primary drive failure" in joined
    assert "frame capture failed" in joined
    assert proof["state"] == {"screen_class": "HomeScreen", "landmarks": {}}


@pytest.mark.ui
@pytest.mark.parametrize("journey_id", CORE_DESTINATION_JOURNEYS)
def test_feature_map_core_destination_proof(journey_id: str, tmp_path: Path) -> None:
    summary = run_journeys_cli([journey_id], out_dir=tmp_path, timeout_s=90.0)
    assert summary["total"] == 1
    result = summary["journeys"][0]
    assert result["passed"] is True, f"{journey_id} failed: {result['failures']}"
    assert result["failures"] == []
    assert result["real_profile_violations"] == []

    svg_path = tmp_path / journey_id / "frame.svg"
    txt_path = tmp_path / journey_id / "frame.txt"
    proof_path = tmp_path / journey_id / "proof.json"
    assert svg_path.is_file() and txt_path.is_file() and proof_path.is_file()

    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "cdnjs.cloudflare.com" not in svg_text
    assert txt_path.read_text(encoding="utf-8").strip() != ""
