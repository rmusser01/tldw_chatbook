"""Version-pinned project and linked media edits on a saved Studio deck."""

from __future__ import annotations

import json

from ..Sync_Interop.research_studio_deck import (
    DeckAssets,
    MAX_IMAGES_PER_SLIDE,
    asset_bytes,
    deck_version,
    media_extension,
    media_mime,
)
from ..Utils.path_validation import validate_filename
from ..Workspaces.research_studio import ResearchStudioStore, StudioArtifact


def _at(items: list, index: int) -> dict:
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("Choose a slide or media entry in this presentation")
    return items[index]


def _links(slide: dict) -> list[dict]:
    meta = slide.get("metadata", {})
    images = meta.get("images", [])
    audio = meta.get("studio", {}).get("audio")
    return [*images, audio] if audio else images


def _remaining(deck: dict) -> DeckAssets:
    """Retire deleted bytes only when no other slide still references them."""
    original = deck.pop("assets", {})
    return DeckAssets(
        existing={
            link["asset_ref"]: original[link["asset_ref"]]
            for slide in deck["slides"]
            for link in _links(slide)
        }
    )


class _SavedDeck:
    """A version-pinned view. All indexes are zero based and images precede narration."""

    def __init__(
        self, store: ResearchStudioStore, workspace_id: str, saved: StudioArtifact
    ) -> None:
        if (
            saved.workspace_id != workspace_id
            or saved.artifact_type != "slides"
            or not saved.file
            or saved.file["mime_type"] != "application/json"
        ):
            raise ValueError("Choose a saved Studio JSON presentation")
        self._store = store
        self._workspace_id = workspace_id
        self._saved = saved
        self._name = saved.file["display_name"]

    def _open(self) -> dict:
        # read_file verifies the entire file, including its links and asset digests.
        data = self._store.read_file(
            self._workspace_id, self._saved.id, expected_version=self._saved.version
        )
        return json.loads(data)

    def _save(self, deck: dict, assets: DeckAssets) -> StudioArtifact:
        # The owner transaction adds history from the pinned previous file.
        deck.pop("history", None)
        return self._store.update(
            self._workspace_id,
            self._saved.id,
            expected_version=self._saved.version,
            file_name=self._name,
            file_bytes=assets.encode(deck),
        )


def _check_title(title: str) -> None:
    if (
        not isinstance(title, str)
        or not title.strip()
        or len(title) > 1024
        or "\0" in title
    ):
        raise ValueError("Enter a presentation title of up to 1024 characters")


def _blank_slide(order: int) -> dict:
    return {
        "order": order,
        "layout": "content",
        "title": "",
        "content": "",
        "speaker_notes": "",
    }


def new_project(title: str) -> dict:
    """Build a complete original for a new project without deriving a path from its title."""
    _check_title(title)
    data = DeckAssets().encode({"title": title, "slides": [_blank_slide(0)]})
    return {"file_name": "Presentation.json", "file_bytes": data}


def _media(deck: dict, slide: dict, number: int) -> list[dict]:
    media = []
    for index, link in enumerate(_links(slide)):
        mime = deck["assets"][link["asset_ref"]]["mime"]
        kind = mime.split("/")[0]
        slot = f"image-{index + 1}" if kind == "image" else "audio"
        name = f"slide-{number}-{slot}.{media_extension(mime)}"
        media.append({"name": name, "kind": kind, "index": index})
    return media


class DeckProject(_SavedDeck):
    """Author the saved workspace revision, preserving independent card metadata."""

    def versions(self) -> list[dict]:
        """List portable version numbers, oldest to current, without inline media."""
        deck = self._open()
        versions = [*deck.get("history", {}).get("versions", []), deck]
        return [
            {
                "number": number,
                "title": item["title"],
                "slide_count": len(item["slides"]),
                "first_slide": item["slides"][0].get("title") or "Slide 1",
            }
            for number, item in enumerate(versions, 1)
        ]

    def restore(self, version: int) -> StudioArtifact:
        """Save a prior project state on this card without replacing later history."""
        deck = self._open()
        selected = deck_version(deck, version)
        current = deck_version(
            deck, len(deck.get("history", {}).get("versions", [])) + 1
        )
        if selected == current:
            return self._saved
        return self._save(selected, _remaining(selected))

    def read(self, version: int | None = None) -> dict:
        """Read a text and media index without passing large media buffers to the UI."""
        deck = self._open()
        if version is not None:
            deck = deck_version(deck, version)
        return {
            "title": deck["title"],
            "slides": [
                {
                    "title": slide.get("title") or "",
                    "content": slide["content"],
                    "speaker_notes": slide.get("speaker_notes") or "",
                    "layout": slide.get("layout") or "",
                    "media": _media(deck, slide, number),
                }
                for number, slide in enumerate(deck["slides"], 1)
            ],
        }

    def edit(
        self,
        index: int,
        *,
        title: str,
        content: str,
        speaker_notes: str,
        project_title: str,
    ) -> StudioArtifact:
        """Update only the authored text. Keep slide layout, timing, order and media."""
        _check_title(project_title)
        if any(
            not isinstance(value, str) or "\0" in value
            for value in (title, content, speaker_notes)
        ):
            raise ValueError("Invalid slide text")
        deck = self._open()
        slide = _at(deck["slides"], index)
        slide.update(title=title, content=content, speaker_notes=speaker_notes)
        deck["title"] = project_title
        return self._save(deck, _remaining(deck))

    def _reorder(self, deck: dict) -> StudioArtifact:
        for order, slide in enumerate(deck["slides"]):
            slide["order"] = order
        return self._save(deck, _remaining(deck))

    def insert(self, index: int) -> StudioArtifact:
        """Insert a blank slide before the given position, or append at the end."""
        deck = self._open()
        slides = deck["slides"]
        if type(index) is not int or not 0 <= index <= len(slides):
            raise ValueError("Choose a position in this presentation")
        slides.insert(index, _blank_slide(index))
        return self._reorder(deck)

    def move(self, index: int, target: int) -> StudioArtifact:
        """Move the whole slide to its final zero-based position."""
        deck = self._open()
        slides = deck["slides"]
        _at(slides, index)
        _at(slides, target)
        if index == target:
            return self._saved
        slides.insert(target, slides.pop(index))
        return self._reorder(deck)

    def remove(self, index: int) -> StudioArtifact:
        """Remove one slide and only the media that no remaining slide uses."""
        deck = self._open()
        slides = deck["slides"]
        _at(slides, index)
        if len(slides) == 1:
            raise ValueError("Keep at least one slide")
        del slides[index]
        return self._reorder(deck)


class DeckMedia(_SavedDeck):
    """Edit a slide's ordered images and optional narration."""

    def slides(self) -> list[dict]:
        """List slide titles and safe local export names without exposing encoded bytes."""
        deck = self._open()
        return [
            {
                "title": slide.get("title") or f"Slide {number}",
                "media": _media(deck, slide, number),
            }
            for number, slide in enumerate(deck["slides"], 1)
        ]

    def read(self, slide: int, index: int) -> bytes:
        """Read an original offline, checking that the displayed version is still current."""
        deck = self._open()
        ref = _at(_links(_at(deck["slides"], slide)), index)["asset_ref"]
        return asset_bytes(ref, deck["assets"][ref])

    def link(self, slide: int, *, file_name: str, file_bytes: bytes) -> StudioArtifact:
        """Append an image or replace just the narration on one slide."""
        mime = media_mime(validate_filename(file_name))
        deck = self._open()
        meta = _at(deck["slides"], slide).setdefault("metadata", {})
        if mime.startswith("audio/"):
            studio = meta.setdefault("studio", {})
            studio.pop("audio", None)
            assets = _remaining(deck)
            studio["audio"] = {"asset_ref": assets.add(mime, file_bytes)}
        else:
            images = meta.setdefault("images", [])
            if len(images) >= MAX_IMAGES_PER_SLIDE:
                raise ValueError("This slide already has ten images")
            assets = _remaining(deck)
            images.append({"asset_ref": assets.add(mime, file_bytes)})
        return self._save(deck, assets)

    def remove(self, slide: int, index: int) -> StudioArtifact:
        """Unlink one entry while preserving slide order, timing and all other media."""
        deck = self._open()
        item = _at(deck["slides"], slide)
        _at(_links(item), index)
        meta = item["metadata"]
        if index < len(meta.get("images", [])):
            del meta["images"][index]
            if not meta["images"]:
                del meta["images"]
        else:
            del meta["studio"]["audio"]
            if not meta["studio"]:
                del meta["studio"]
        if not meta:
            del item["metadata"]
        return self._save(deck, _remaining(deck))
