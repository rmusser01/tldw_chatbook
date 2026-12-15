import asyncio
from copy import copy, deepcopy
from dataclasses import replace
from uuid import UUID

import pytest
from PIL import Image as PILImage

from tldw_chatbook.Chat import attachment_core
from tldw_chatbook.Chat.attachment_core import (
    DEFAULT_MAX_HISTORY_IMAGES,
    PendingAttachment,
    image_content_parts,
    max_history_images,
    process_attachment_path,
    vision_block_reason,
)


def _pending_attachment(name: str) -> PendingAttachment:
    return PendingAttachment(
        file_path=f"/unused/{name}",
        display_name=name,
        file_type="image",
        insert_mode="attachment",
        data=b"image",
        mime_type="image/png",
        original_size=5,
        processed_size=5,
    )


def test_pending_attachment_identity_is_unique_opaque_uuid4_and_copy_stable():
    first = _pending_attachment("first.png")
    second = _pending_attachment("second.png")

    assert type(first.attachment_id) is str
    assert UUID(first.attachment_id).version == 4
    assert first.attachment_id != second.attachment_id
    assert copy(first).attachment_id == first.attachment_id
    assert deepcopy(first).attachment_id == first.attachment_id
    assert replace(first).attachment_id == first.attachment_id


def _write_png(path, size=(4, 4)):
    PILImage.new("RGB", size, color=(200, 10, 10)).save(path, format="PNG")


def test_process_attachment_path_rejects_paths_outside_allowed_root(tmp_path):
    outside = tmp_path / "evil.txt"
    outside.write_text("nope")
    with pytest.raises(ValueError, match="outside allowed directories"):
        asyncio.run(
            process_attachment_path(str(outside), allowed_root=str(tmp_path / "inner"))
        )


def test_process_attachment_path_rejects_oversized_files(tmp_path, monkeypatch):
    big = tmp_path / "big.txt"
    big.write_text("x" * 64)
    monkeypatch.setattr(attachment_core, "MAX_ATTACHMENT_BYTES", 16)
    with pytest.raises(ValueError, match="File too large"):
        asyncio.run(process_attachment_path(str(big), allowed_root=str(tmp_path)))


@pytest.mark.bootstrap_profile
def test_process_attachment_path_inlines_text_files(tmp_path):
    note = tmp_path / "notes.md"
    note.write_text("# hello\nworld")
    attachment = asyncio.run(
        process_attachment_path(str(note), allowed_root=str(tmp_path))
    )
    assert attachment.insert_mode == "inline"
    assert attachment.file_type == "text"
    assert "world" in (attachment.text_content or "")
    assert attachment.data is None
    assert attachment.display_name == "notes.md"
    assert attachment.label.startswith("notes.md · ")


def test_inline_attachment_label_shows_real_file_size_not_wrapped_size():
    """TASK-376: an inserted text file's pill shows the file size the user picked,
    not the larger wrapped-content length ('115 B' for a 60 B file)."""
    from tldw_chatbook.Chat.attachment_core import PendingAttachment, _format_size

    inline = PendingAttachment(
        file_path="/x/notes.txt",
        display_name="notes.txt",
        file_type="text",
        insert_mode="inline",
        text_content="wrapped-and-longer",
        original_size=60,
        processed_size=115,
    )
    assert _format_size(60) in inline.label
    assert _format_size(115) not in inline.label

    # Real attachments (images) keep the processed (attached) byte size.
    attach = PendingAttachment(
        file_path="/x/photo.png",
        display_name="photo.png",
        file_type="image",
        insert_mode="attachment",
        data=b"x" * 240,
        original_size=1000,
        processed_size=240,
    )
    assert _format_size(240) in attach.label


def test_inline_attachment_label_reports_zero_for_empty_file():
    """TASK-376 (Qodo #818): a genuinely empty inline file shows its real 0-byte
    size, not a fallback to the wrapped-content length."""
    from tldw_chatbook.Chat.attachment_core import PendingAttachment, _format_size

    empty = PendingAttachment(
        file_path="/x/empty.txt",
        display_name="empty.txt",
        file_type="text",
        insert_mode="inline",
        text_content="wrapper-header\n\nwrapper-footer",
        original_size=0,
        processed_size=30,
    )
    assert empty.label == f"empty.txt · {_format_size(0)}"
    assert _format_size(30) not in empty.label


@pytest.mark.bootstrap_profile
def test_process_attachment_path_attaches_images(tmp_path):
    image = tmp_path / "photo.png"
    _write_png(image)
    attachment = asyncio.run(
        process_attachment_path(str(image), allowed_root=str(tmp_path))
    )
    assert attachment.insert_mode == "attachment"
    assert attachment.file_type == "image"
    assert isinstance(attachment.data, bytes) and attachment.data
    assert attachment.mime_type == "image/png"
    assert attachment.processed_size == len(attachment.data)


@pytest.mark.bootstrap_profile
def test_attach_original_keeps_raster_bytes_and_rejects_a_false_image_extension(
    tmp_path,
):
    image = tmp_path / "photo.png"
    _write_png(image)
    original = image.read_bytes()
    saved = asyncio.run(
        process_attachment_path(str(image), allowed_root=str(tmp_path), as_file=True)
    )
    assert (saved.data, saved.display_name, saved.mime_type, saved.file_path) == (
        original,
        "photo.png",
        "image/png",
        "",
    )
    image.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="valid image"):
        asyncio.run(
            process_attachment_path(
                str(image), allowed_root=str(tmp_path), as_file=True
            )
        )


@pytest.mark.bootstrap_profile
def test_attach_original_svg_is_preserved_as_a_document(tmp_path):
    image = tmp_path / "chart.svg"
    original = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
    image.write_bytes(original)
    saved = asyncio.run(
        process_attachment_path(str(image), allowed_root=str(tmp_path), as_file=True)
    )
    assert (saved.file_type, saved.mime_type, saved.data) == (
        "file",
        "image/svg+xml",
        original,
    )


def test_vision_block_reason_none_for_vision_model():
    assert vision_block_reason("OpenAI", "gpt-4o") is None


def test_vision_block_reason_names_model_and_override():
    reason = vision_block_reason("llama_cpp", "text-model-7b")
    assert reason is not None
    assert "text-model-7b" in reason
    assert "can't accept images" in reason
    assert "[model_capabilities.models]" in reason


class _StubRegistry:
    def __init__(self, capabilities):
        self._capabilities = capabilities

    def get_model_capabilities(self, provider, model):
        return dict(self._capabilities)


def test_max_history_images_uses_capability_value(monkeypatch):
    monkeypatch.setattr(
        attachment_core,
        "_get_capabilities_registry",
        lambda: _StubRegistry({"vision": True, "max_images": 5}),
    )
    assert max_history_images("Anthropic", "any-vision-model") == 5


def test_max_history_images_defaults_when_capability_absent(monkeypatch):
    monkeypatch.setattr(
        attachment_core,
        "_get_capabilities_registry",
        lambda: _StubRegistry({"vision": True}),
    )
    assert max_history_images("FakeProv", "fake-model") == DEFAULT_MAX_HISTORY_IMAGES
    assert max_history_images("OpenAI", None) == DEFAULT_MAX_HISTORY_IMAGES


def test_image_content_parts_builds_data_url():
    parts = image_content_parts("look", b"\x89PNG", "image/png")
    assert parts[0] == {"type": "text", "text": "look"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    only_image = image_content_parts("", b"\x89PNG", "image/png")
    assert [p["type"] for p in only_image] == ["image_url"]


@pytest.mark.bootstrap_profile
def test_process_attachment_bytes_builds_image_pending():
    import asyncio
    from io import BytesIO

    from PIL import Image as PILImage

    from tldw_chatbook.Chat.attachment_core import process_attachment_bytes

    buffer = BytesIO()
    PILImage.new("RGB", (32, 32), (200, 10, 10)).save(buffer, format="PNG")
    data = buffer.getvalue()

    attachment = asyncio.run(
        process_attachment_bytes(data, display_name="clipboard-20260713-120000.png")
    )
    assert attachment.insert_mode == "attachment"
    assert attachment.file_type == "image"
    assert attachment.file_path == ""
    assert attachment.mime_type == "image/png"
    assert attachment.display_name == "clipboard-20260713-120000.png"
    assert attachment.data and attachment.processed_size == len(attachment.data)


@pytest.mark.bootstrap_profile
def test_process_attachment_bytes_rejects_corrupt_and_oversized(monkeypatch):
    import asyncio

    import pytest as _pytest

    from tldw_chatbook.Chat import attachment_core
    from tldw_chatbook.Chat.attachment_core import process_attachment_bytes

    with _pytest.raises(ValueError, match="not a valid image"):
        asyncio.run(process_attachment_bytes(b"junk", display_name="x.png"))

    monkeypatch.setattr(attachment_core, "max_image_bytes", lambda: 4)
    with _pytest.raises(ValueError, match="too large"):
        asyncio.run(process_attachment_bytes(b"12345678", display_name="big.png"))


def test_image_url_part_and_content_parts_agree():
    from tldw_chatbook.Chat.attachment_core import image_content_parts, image_url_part

    part = image_url_part(b"\x89PNG", "image/png")
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    combined = image_content_parts("hi", b"\x89PNG", "image/png")
    assert combined[-1] == part


# The bytes-fallback fault-injection test that lived here monkeypatched
# ChatImageHandler._process_image_data, which process_attachment_bytes stopped
# calling in TASK-222 — the test passed vacuously (its fixture PNG succeeds
# through the real pipeline either way). Superseded by
# Tests/Chat/test_image_payload.py::test_process_attachment_bytes_fallback_probes_mime,
# which injects the failure at the seam actually called (prepare_image_payload)
# and additionally asserts the fallback's probed mime. Removed per TASK-230.


# --- task-32804.12: [chat.images] readers accept a preloaded section --------
# Per-attachment validation reads the format allowlist AND the size cap; the
# payload build reads the resize bound. Each reader used to re-enter the
# storage-admission scope (~7 ms a pass). They now accept a section loaded once
# via load_chat_images_config(); the section path must not touch get_cli_setting
# and must equal the live read.


def test_chat_images_readers_section_path_skips_get_cli_setting(monkeypatch):
    import tldw_chatbook.config as cfg

    def _boom(*a, **k):
        raise AssertionError("get_cli_setting called on the section path")

    monkeypatch.setattr(cfg, "get_cli_setting", _boom)
    section = {
        "supported_formats": [".png", "jpg", ".png"],  # dedup + dot-normalize
        "max_size_mb": 3,
        "resize_max_dimension": 512,
    }
    assert attachment_core.supported_image_formats(section) == (".png", ".jpg")
    assert attachment_core.max_image_bytes(section) == 3 * 1024 * 1024
    assert attachment_core.image_resize_max_dimension(section) == 512


def test_chat_images_readers_section_path_defaults_on_missing_keys(monkeypatch):
    import tldw_chatbook.config as cfg

    monkeypatch.setattr(
        cfg, "get_cli_setting", lambda *a, **k: (_ for _ in ()).throw(AssertionError())
    )
    # empty section -> documented defaults, no live read
    assert attachment_core.max_image_bytes({}) == attachment_core.MAX_IMAGE_BYTES
    assert (
        attachment_core.image_resize_max_dimension({})
        == attachment_core.DEFAULT_RESIZE_MAX_DIMENSION
    )
    # None section (absent [chat.images]) behaves like empty
    assert attachment_core.max_image_bytes(None) == attachment_core.MAX_IMAGE_BYTES


def test_chat_images_readers_section_equals_live_read(monkeypatch):
    section = {"max_size_mb": 7, "resize_max_dimension": 640}
    monkeypatch.setattr(
        attachment_core, "load_chat_images_config", lambda: section
    )
    # unset-section path (fetches via load_chat_images_config) == passing it in
    assert attachment_core.max_image_bytes() == attachment_core.max_image_bytes(section)
    assert (
        attachment_core.image_resize_max_dimension()
        == attachment_core.image_resize_max_dimension(section)
    )
