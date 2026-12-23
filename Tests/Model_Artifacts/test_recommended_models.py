"""The recommended list, and finding its exact files in a repository (TASK-48371)."""

from __future__ import annotations

import pytest

from tldw_chatbook.Model_Artifacts.model_browser_state import variant_guidance
from tldw_chatbook.Model_Artifacts.recommended_models import (
    RECOMMENDED_MODELS,
    recommendation_for,
    recommended_candidate,
)
from tldw_chatbook.Model_Artifacts.remote_huggingface import (
    RemoteGGUFCandidate,
    RemoteGGUFFile,
    is_exact_repository,
)

_DIGEST = "b" * 64


def _candidate(*names: str) -> RemoteGGUFCandidate:
    return RemoteGGUFCandidate(
        label=names[0],
        files=tuple(RemoteGGUFFile(name, 1, _DIGEST) for name in names),
        total_bytes=len(names),
    )


def _auxiliary(entry) -> list[RemoteGGUFCandidate]:
    """Companion files that sit beside the main model and share its name."""
    return [_candidate(f"mmproj-{entry.files[0]}"), _candidate(f"mtp-{entry.files[0]}")]


def test_list_has_one_starting_pick_and_three_distinct_alternatives() -> None:
    assert [entry.slot.split(" · ")[0] for entry in RECOMMENDED_MODELS] == [
        "Best starting point",
        "Lightweight",
        "Coding",
        "Reasoning",
    ]
    assert len({entry.repository for entry in RECOMMENDED_MODELS}) == 4


@pytest.mark.parametrize("entry", RECOMMENDED_MODELS, ids=lambda e: e.repository)
def test_entry_is_inspectable_and_describes_its_own_files(entry) -> None:
    """A mistyped repository, file type or incomplete shard list must not ship."""
    assert is_exact_repository(entry.repository)
    assert entry.title and entry.reason and entry.license_label
    assert entry.total_bytes > 0
    guidance = variant_guidance(
        entry.files[0],
        total_bytes=entry.total_bytes,
        file_count=len(entry.files),
        source_index=0,
        filenames=entry.files[1:],
    )
    assert guidance.quantization == entry.quantization
    if len(entry.files) > 1:
        count = len(entry.files)
        assert [name[-len("-00001-of-00003.gguf") :] for name in entry.files] == [
            f"-{index:05d}-of-{count:05d}.gguf" for index in range(1, count + 1)
        ]


@pytest.mark.parametrize("entry", RECOMMENDED_MODELS, ids=lambda e: e.repository)
def test_exact_file_set_is_found_among_auxiliary_files(entry) -> None:
    main = _candidate(*entry.files)
    assert recommended_candidate(entry.repository, [*_auxiliary(entry), main]) == main
    assert recommended_candidate(entry.repository, _auxiliary(entry)) is None


def test_part_of_a_shard_set_is_not_the_recommendation() -> None:
    entry = next(entry for entry in RECOMMENDED_MODELS if len(entry.files) > 1)
    partial = [_candidate(*entry.files[:-1]), _candidate(entry.files[0])]
    assert recommended_candidate(entry.repository, partial) is None


def test_other_repositories_have_no_recommendation() -> None:
    entry = RECOMMENDED_MODELS[0]
    assert recommendation_for("owner/repository") is None
    assert recommendation_for(None) is None
    assert recommended_candidate("owner/repository", [_candidate(*entry.files)]) is None
