"""Local half of the offline versioned Chatbook/server comparison."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tldw_chatbook.DB.research_radar import Publication
from tldw_chatbook.Research_Interop.academic_providers import _clean_doi
from tldw_chatbook.Research_Interop.radar import ProviderPage, checked_page
from tldw_chatbook.Subscriptions.radar_cards import PaperCard
from tldw_chatbook.Subscriptions.radar_pairs import _intact_finding
from tldw_chatbook.Subscriptions.radar_review import Paper

CASES = json.loads(
    (Path(__file__).parent / "fixtures/research_radar_contract_v1.json").read_text()
)
pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("case", CASES["doi"])
def test_doi(case):
    raw = case["input"]
    assert Publication.normalize_doi(raw) == _clean_doi(raw) == case["expected"]
    assert Publication.normalize_doi(_clean_doi(raw)) == case["expected"]


@pytest.mark.parametrize("case", CASES["arxiv"])
def test_repeated_work(case):
    rows = tuple(
        dict(id=f"https://arxiv.org/abs/{identifier}") for identifier in case["ids"]
    )
    page = checked_page(ProviderPage("arxiv", "q", "complete", rows, 2), 2, 1)
    assert page.status == ("failed" if case["expected"] else "complete")
    if case["expected"]:
        assert page.reason == "inconsistent_page"


@pytest.mark.parametrize("case", CASES["openalex"])
def test_openalex_repeated_work(case):
    rows = tuple(dict(id=identifier) for identifier in case["ids"])
    page = checked_page(ProviderPage("openalex", "q", "complete", rows, 2), 2, 1)
    assert page.status == ("failed" if case["expected"] else "complete")
    if case["expected"]:
        assert page.reason == "inconsistent_page"


@pytest.mark.parametrize("case", CASES["passage"])
def test_intact_passage(case):
    abstract = case["abstract"]
    card = PaperCard.parse(
        json.dumps({"findings": case["quote"]}), title="Trial", abstract=abstract
    )
    paper = Paper(1, 1, "Trial", "https://example.org/a", abstract, card, ())
    assert _intact_finding(paper) is case["expected"]


def test_contract_reports_missing_capability_and_unexpected_difference(tmp_path):
    core = tmp_path / "tldw_Server_API/app/core/Research/discovery"
    core.mkdir(parents=True)
    (core / "identity.py").write_text("def normalize_doi(value): return 'wrong'\n")
    cli = Path(__file__).parents[2] / "scripts/compare_research_radar_contract.py"
    result = subprocess.run(
        [sys.executable, str(cli), "--server-root", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "mismatch doi" in result.stdout and "missing arxiv" in result.stdout
