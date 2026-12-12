"""Copy live-turn run summaries into ``results/`` without local paths or raw stamps.

    python collect_live.py <runs dir> <label> [<label> ...]

Each ``<runs dir>/<label>/results.json`` becomes ``results/live-<label>.json``.
Wall-clock stamps (``sent`` and the like) are dropped: they identify nothing
once the raw logs are gone. Paths under the user's home are replaced.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SPIKE = Path(__file__).resolve().parent
DROP = {"sent", "t_shown", "t_took", "argv", "boot_to_shell_ms_note"}
HOME = re.compile(r"[A-Za-z]:\\+Users\\+[^\\\"]+(\\+[^\"\s]*)?")


def clean(value: object) -> object:
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in DROP}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, str):
        return HOME.sub("<local path>", value)
    return value


def main() -> int:
    runs = Path(sys.argv[1])
    for label in sys.argv[2:]:
        data = json.loads((runs / label / "results.json").read_text(encoding="utf-8"))
        target = SPIKE / "results" / f"live-{label}.json"
        target.write_text(json.dumps(clean(data), indent=2) + "\n", encoding="utf-8")
        print(f"{target.name}: {'FAILED' if data.get('failed') else 'ok'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
