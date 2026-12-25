"""Chatbook's short list of GGUF models for people new to local models.

Plain data: edit :data:`RECOMMENDED_MODELS` to change the list. Files are
named, not pinned to a revision, because the inspection that follows pins the
repository's current commit. Sizes and licences were read from Hugging Face on
2026-12-22; the inspection shows the current values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .remote_huggingface import RemoteGGUFCandidate


@dataclass(frozen=True)
class RecommendedModel:
    """One recommended repository and the exact file set to choose in it."""

    slot: str
    title: str
    reason: str
    repository: str
    files: tuple[str, ...]
    quantization: str
    total_bytes: int
    license_label: str


#: Display order; the first entry is the starting pick.
RECOMMENDED_MODELS: tuple[RecommendedModel, ...] = (
    RecommendedModel(
        slot="Best starting point",
        title="Gemma 4 E4B Instruct",
        reason="Everyday chat, questions and summaries.",
        repository="ggml-org/gemma-4-E4B-it-GGUF",
        files=("gemma-4-E4B-it-Q4_0.gguf",),
        quantization="Q4_0",
        total_bytes=4_590_807_392,
        license_label="Apache-2.0",
    ),
    RecommendedModel(
        slot="Lightweight",
        title="Gemma 4 E2B Instruct",
        reason="The same everyday tasks with a smaller download.",
        repository="ggml-org/gemma-4-E2B-it-GGUF",
        files=("gemma-4-E2B-it-Q4_0.gguf",),
        quantization="Q4_0",
        total_bytes=2_841_481_184,
        license_label="Apache-2.0",
    ),
    RecommendedModel(
        slot="Coding",
        title="Nanbeige 4.2 3B",
        reason="A compact choice for writing, explaining and fixing code.",
        repository="bartowski/Nanbeige_Nanbeige4.2-3B-GGUF",
        files=("Nanbeige_Nanbeige4.2-3B-Q4_K_M.gguf",),
        quantization="Q4_K_M",
        total_bytes=2_684_023_968,
        license_label="Apache-2.0",
    ),
    RecommendedModel(
        slot="Reasoning · larger download",
        title="Qwen4 35B A3B",
        reason="Multi-step problems, on a computer with plenty of memory.",
        repository="ggml-org/Qwen4-35B-A3B-GGUF",
        files=(
            "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
            "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
        ),
        quantization="Q4_K_M",
        total_bytes=32_897_838_496,
        license_label="Apache-2.0",
    ),
)


def recommendation_for(repository: str | None) -> RecommendedModel | None:
    """Return the entry for an exact repository ID, or None."""
    return next(
        (entry for entry in RECOMMENDED_MODELS if entry.repository == repository),
        None,
    )


def recommended_candidate(
    repository: str,
    candidates: Iterable[RemoteGGUFCandidate],
) -> RemoteGGUFCandidate | None:
    """Return the candidate that is exactly the recommended file set.

    Args:
        repository: Exact repository ID the candidates belong to.
        candidates: The repository's selectable files and complete shard sets.

    Returns:
        The matching candidate, or None when the repository is not on the list
        or no longer offers that exact file or complete shard set.
    """
    entry = recommendation_for(repository)
    if entry is None:
        return None
    return next(
        (
            candidate
            for candidate in candidates
            if tuple(item.upstream_path for item in candidate.files) == entry.files
        ),
        None,
    )
