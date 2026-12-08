"""Exercise the standalone command and reopen its media store in the same profile."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
COMMAND = ROOT / "Helper_Scripts" / "Mass-Ingestion" / "mass_ingest.py"


@pytest.fixture
def profile(tmp_path):
    def configure(name):
        config = tmp_path / "config.toml"
        config.write_text(f'[general]\nusers_name = "{name}"\n', encoding="utf-8")
        env = os.environ.copy()
        env.update(
            HOME=str(tmp_path),
            USERPROFILE=str(tmp_path),
            XDG_CONFIG_HOME=str(tmp_path / "config"),
            XDG_DATA_HOME=str(tmp_path / "data"),
            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
            TLDW_CONFIG_PATH=str(config),
            PYTHONPATH=os.pathsep.join(
                (
                    str(ROOT),
                    str(ROOT / "packages/tldw_profile_core/src"),
                    env.get("PYTHONPATH", ""),
                )
            ),
            PYTHONDONTWRITEBYTECODE="1",
        )
        return env

    return configure


def run(env, *args, check=True):
    return subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("name", ["default_user", "named-audit-reader"])
def test_standalone_import_is_visible_on_profile_reopen(tmp_path, profile, name):
    env = profile(name)
    source = tmp_path / "input"
    source.mkdir()
    (source / "unique-standalone.txt").write_text("Hello from this profile.")
    run(env, COMMAND, source)
    opened = run(
        env,
        "-c",
        "from tldw_chatbook.config import get_media_db_path; print(get_media_db_path())",
    )
    destination = Path(opened.stdout.strip().splitlines()[-1])
    assert destination.parent.name == name
    assert destination.is_file()
    with sqlite3.connect(f"file:{destination}?mode=ro", uri=True) as db:
        assert db.execute(
            "SELECT count(*) FROM Media WHERE title LIKE '%unique-standalone%'"
        ).fetchone() == (1,)
    assert not (tmp_path / ".local/share/tldw_cli/tldw_cli_media_v2.db").exists()


@pytest.mark.parametrize("overlap", [0, 25, None])
def test_explicit_database_and_chunk_overlap_round_trip(tmp_path, profile, overlap):
    env = profile("reader")
    source = tmp_path / "input"
    source.mkdir()
    words = [f"term{i}" for i in range(640)]
    (source / "text.txt").write_text(" ".join(words))
    path = tmp_path / "selected.db"
    flags = ["--chunk-overlap", str(overlap)] if overlap is not None else []
    run(
        env,
        COMMAND,
        source,
        "--db-path",
        path,
        "--chunk-method",
        "words",
        "--chunk-size",
        "200",
        *flags,
    )
    with sqlite3.connect(path) as db:
        chunks = [
            row[0].split()
            for row in db.execute(
                "SELECT chunk_text FROM UnvectorizedMediaChunks ORDER BY chunk_index"
            )
        ]
    assert chunks
    if overlap == 0:
        assert len(chunks) == 4
        assert [word for chunk in chunks for word in chunk] == words
    else:
        assert chunks[1][0] in chunks[0]
        if overlap is not None:
            assert chunks[1][0] == words[200 - overlap]


def test_non_numeric_overlap_is_rejected(tmp_path, profile):
    result = run(
        profile("reader"), COMMAND, tmp_path, "--chunk-overlap", "bad", check=False
    )
    assert result.returncode == 2
    assert "--chunk-overlap" in result.stderr
