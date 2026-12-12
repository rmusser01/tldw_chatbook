"""On-device, extractive Studio drafts. Only the editor's Save persists one."""

from __future__ import annotations

import re
from typing import Any

from .contracts import ResearchSourceSummary, WorkspaceDataSource
from .controller import ResearchWorkspaceController

KIND_LABELS = {
    "summary": "Summary",
    "report": "Report",
    "compare_sources": "Source comparison",
    "flashcards": "Flashcards",
    "quiz": "Quiz",
}
MAX_DRAFT_SOURCES = 20
_PAGE_SIZE = 100
_PREVIEW_LENGTH = 3000


class DraftUnavailable(ValueError):
    """A recovery message suitable for display without owner diagnostics."""


async def generate_studio_draft(
    controller: ResearchWorkspaceController, artifact_type: str
) -> dict[str, Any]:
    """Read selected, ready Local sources in workspace order for a new draft.

    Args:
        controller: Research controller with the target workspace selected.
        artifact_type: A supported Studio output kind.

    Returns:
        Draft values ready for review before calling ResearchStudioStore.create.

    Raises:
        DraftUnavailable: Selection, authority or source content is unsuitable.
    """
    if artifact_type not in KIND_LABELS:
        raise DraftUnavailable("Choose a supported Studio output.")
    capture = controller.capture_request()
    ref = capture.ref
    port = controller.port_for_data_source(WorkspaceDataSource.LOCAL)
    if ref.data_source is not WorkspaceDataSource.LOCAL or port is None:
        raise DraftUnavailable("Choose a local workspace to generate a draft.")
    await controller.require_workspace_capability(ref, "preview_source")
    passages: list[tuple[ResearchSourceSummary, str]] = []
    offset = 0
    while len(passages) < MAX_DRAFT_SOURCES:
        page = await port.list_sources(ref, limit=_PAGE_SIZE, offset=offset)
        selected = [row for row in page.items if row.selected and row.ready]
        if any(row.ref != ref for row in selected):
            raise DraftUnavailable("Source membership changed. Refresh Sources.")
        if selected:
            readiness = await port.get_readiness(
                ref, source_ids=tuple(row.source_id for row in selected)
            )
            ready = {
                (item.source_id, item.catalog_item_id)
                for item in readiness
                if item.ref == ref
                and item.text_ready
                and item.fts_ready
                and not item.stale
            }
            for row in selected:
                identity = (row.source_id, row.catalog_item_id)
                if identity not in ready:
                    continue
                preview = await port.preview_source(
                    ref, row.source_id, max_chars=_PREVIEW_LENGTH, snippet_limit=0
                )
                if (
                    preview.ref != ref
                    or (preview.source_id, preview.catalog_item_id) != identity
                ):
                    raise DraftUnavailable(
                        "Source membership changed. Refresh Sources."
                    )
                if preview.text.strip():
                    passages.append((row, preview.text))
                if len(passages) == MAX_DRAFT_SOURCES:
                    break
        if not page.has_more or not page.items:
            break
        offset += len(page.items)
    if not controller.is_current_request(capture):
        raise DraftUnavailable("The workspace changed. Reopen Studio.")
    if not passages:
        raise DraftUnavailable("Select a ready source with text, then try again.")
    if artifact_type == "compare_sources" and len(passages) < 2:
        raise DraftUnavailable("Select at least two ready sources to compare.")
    return _compose(artifact_type, passages)


def _compose(
    kind: str, passages: list[tuple[ResearchSourceSummary, str]]
) -> dict[str, Any]:
    from ..Media.local_media_reading_service import LocalMediaReadingService

    extract = LocalMediaReadingService._extractive_summary
    blocks: list[str] = []
    data: dict[str, Any] = {}
    for row, text in passages:
        title = " ".join(row.title.split())[:120]
        excerpt = extract(text, max_chars=400)
        if kind == "summary":
            blocks.append(f"**{title}** — {excerpt}")
        elif kind == "report":
            blocks.append(f"## {title}\n\n{extract(text, max_chars=1600)}")
        elif kind == "compare_sources":
            blocks.append(f"## {title}\n\n{excerpt}")
        else:
            words = list(dict.fromkeys(re.findall(r"\w+", excerpt)))
            if len(words) < 2:
                raise DraftUnavailable(
                    "Study drafts need at least two words in each source."
                )
            answer = max(words, key=len)
            prompt = re.sub(rf"\b{re.escape(answer)}\b", "____", excerpt)
            if kind == "flashcards":
                data.setdefault("flashcards", []).append(
                    {"front": prompt, "back": answer}
                )
                blocks.append(f"**{prompt}**\n\n{answer}")
            else:
                options = sorted(
                    [answer, *[word for word in words if word != answer][:3]]
                )
                data.setdefault("questions", []).append(
                    {
                        "question": prompt,
                        "options": options,
                        "answer": answer,
                        "sourceMediaId": int(row.catalog_item_id),
                    }
                )
                choices = "\n".join(f"- {option}" for option in options)
                blocks.append(f"**{prompt}**\n\n{choices}\n\nAnswer — {answer}")
    if kind == "compare_sources":
        common = set.intersection(
            *(set(re.findall(r"\w{4,}", text.casefold())) for _, text in passages)
        )
        terms = ", ".join(sorted(common)[:12]) or "None found"
        blocks.insert(0, f"## Shared terms in the opening passages\n\n{terms}")
    title = KIND_LABELS[kind] + " · " + " ".join(passages[0][0].title.split())[:80]
    return {
        "title": title,
        "artifact_type": kind,
        "content_type": "text/markdown",
        "content": "\n\n".join(blocks),
        "data": data,
        "metadata": {
            "sourceDetails": [
                {"title": row.title, "sourceType": row.source_type}
                for row, _ in passages
            ]
        },
        "source_ids": tuple(row.source_id for row, _ in passages),
    }
