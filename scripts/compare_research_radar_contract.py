"""Check a trusted, explicitly selected tldw_server checkout with its Python environment."""

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "Tests/Subscriptions/fixtures/research_radar_contract_v1.json"
)
CAPABILITIES = {
    "doi": ("Research.discovery.identity", "normalize_doi"),
    "arxiv": ("Research.discovery.monitoring", "_record_fingerprint"),
    "openalex": ("Research.discovery.monitoring", "_record_fingerprint"),
    "passage": ("Watchlists.academic_cards", "verify"),
}


def evaluate(kind, function, case):
    """Adapt the shared examples to server-owned functions without starting an API."""
    if kind == "doi":
        return function(case["input"])
    if kind == "openalex":
        keys = [
            function(kind, {"provider_ids": {"openalex_id": key}})
            for key in case["ids"]
        ]
        return keys[0] == keys[1]
    if kind == "arxiv":
        keys = [
            function("arxiv", {"arxiv_id": key, "provider_ids": {"arxiv_id": key}})
            for key in case["ids"]
        ]
        return keys[0] == keys[1]
    abstract, quote = case["abstract"], case["quote"]
    version = "a" * 64
    start = abstract.index(quote)
    claim = dict(
        field="principal_finding",
        text=quote,
        start=start,
        end=start + len(quote),
        evidence_version=version,
    )
    try:
        return bool(
            function(json.dumps({"claims": [claim]}), version, abstract, "abstract")[
                "claims"
            ]
        )
    except ValueError as exc:
        if str(exc) != "unverified":
            raise
        return False


def compare(root: Path, cases: dict) -> int:
    """Fail on absent implementations, changed results or incompatible call shapes."""
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(
        f"v{cases['version']} · reference {cases['server_revision']} · checkout {revision or 'unknown'} · {root}"
    )
    sys.path.insert(0, str(root))
    failures = checked = differences = 0
    for kind, (path, attr) in CAPABILITIES.items():
        name = f"tldw_Server_API.app.core.{path}"
        expected_file = root.joinpath(*name.split(".")).with_suffix(".py")
        try:
            if (
                not expected_file.is_file()
                or not expected_file.resolve().is_relative_to(root)
            ):
                raise FileNotFoundError(name)
            module = importlib.import_module(name)
            if Path(module.__file__).resolve() != expected_file.resolve():
                raise ImportError("different checkout")
            function = getattr(module, attr)
        except (
            ImportError,
            OSError,
            AttributeError,
            RuntimeError,
            ValueError,
            SyntaxError,
        ) as exc:
            print(f"missing {kind} · {name}.{attr} · {type(exc).__name__}")
            failures += 1
            continue
        for index, case in enumerate(cases[kind], 1):
            expected = case.get("server", case["expected"])
            checked += 1
            try:
                actual = evaluate(kind, function, case)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                RuntimeError,
            ) as exc:
                print(f"mismatch {kind} #{index} · {type(exc).__name__}")
                failures += 1
                continue
            if actual != expected:
                print(
                    f"mismatch {kind} #{index} · expected {expected!r}, observed {actual!r}"
                )
                failures += 1
            elif expected != case["expected"]:
                differences += 1
                print(
                    f"expected difference {kind} #{index} · local {case['expected']!r}, server {expected!r}"
                )
    print(f"{checked} cases · {differences} expected differences · {failures} failures")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server-root",
        type=Path,
        required=True,
        help="Trusted local tldw_server checkout",
    )
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.exit(compare(args.server_root.resolve(), json.loads(FIXTURE.read_text())))
