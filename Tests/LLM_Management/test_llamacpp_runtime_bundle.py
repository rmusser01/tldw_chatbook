"""Contracts for the managed llama.cpp archive and installed tree."""

import gzip
import hashlib
import io
import os
import tarfile
from pathlib import Path
from threading import Event

import pytest

from tldw_chatbook.LLM_Management import llamacpp_runtime_bundle as bundle


_ROOT = "llama-b12345"
_FILES = {
    "llama-server": b"fixture server executable",
    "libllama.1.2.dylib": b"fixture library",
    "LICENSE": b"MIT fixture",
}
_LINKS = {
    "libllama.1.dylib": "libllama.1.2.dylib",
    "libllama.dylib": "libllama.1.dylib",
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _write_archive(path, *, extras=(), link_target=None, server_size=None):
    with tarfile.open(path, "w:gz", format=tarfile.USTAR_FORMAT) as tar:
        root = tarfile.TarInfo(_ROOT)
        root.type = tarfile.DIRTYPE
        tar.addfile(root)
        for name, data in _FILES.items():
            info = tarfile.TarInfo(f"{_ROOT}/{name}")
            info.size = len(data)
            info.mode = 0o755
            if name == "llama-server" and server_size is not None:
                info.size = server_size
                tar.addfile(info)
            else:
                tar.addfile(info, io.BytesIO(data))
        for extra in extras:
            tar.addfile(extra)
        for name, target in _LINKS.items():
            info = tarfile.TarInfo(f"{_ROOT}/{name}")
            info.type = tarfile.SYMTYPE
            info.linkname = (
                link_target if name == "libllama.dylib" and link_target else target
            )
            tar.addfile(info)


def _repin_archive(pin, archive):
    archive_bytes = archive.read_bytes()
    return bundle.ReleasePin.model_validate(
        {
            **pin.model_dump(mode="json"),
            "archive_size": len(archive_bytes),
            "archive_sha256": _sha256(archive_bytes),
        }
    )


def make_bundle_archive(tmp_path: Path) -> tuple[bundle.ReleasePin, Path]:
    """Create a small reviewed USTAR pin and its archive for installer fixtures."""
    archive = tmp_path / "fixture.tar.gz"
    _write_archive(archive)
    archive_bytes = archive.read_bytes()
    pin = bundle.ReleasePin(
        pin_id="b12345-macos-arm64-cpu",
        tag="b12345",
        commit="1" * 40,
        release_id=11,
        asset_id=12,
        asset_name="llama-b12345-bin-macos-arm64.tar.gz",
        archive_size=len(archive_bytes),
        archive_sha256=_sha256(archive_bytes),
        archive_root=_ROOT,
        executable="llama-server",
        minimum_os="13.3",
        members=(
            *(
                bundle.ReleaseMember(path=name, size=len(data), sha256=_sha256(data))
                for name, data in _FILES.items()
            ),
            *(
                bundle.ReleaseMember(path=name, link_target=target)
                for name, target in _LINKS.items()
            ),
        ),
    )
    return pin, archive


def _seal_payload(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    destination = tmp_path / "bundle"
    bundle.extract_verified_bundle(pin, archive, destination, Event())
    manifest = destination / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    manifest.chmod(0o400)
    destination.chmod(0o500)
    return pin, destination


@pytest.mark.parametrize(
    ("tag", "release_id", "asset_id", "commit", "size", "sha256"),
    [
        (
            "b13145",
            476669095,
            860393988,
            "efa8709c5421c9c9303aeab8e3a30efa5534c118",
            17_274_145,
            "cbc6540d997a89ff2f67c4600d104011d206d85a6f2112380b82a6a902bc109f",
        ),
        (
            "b13144",
            476641401,
            860306428,
            "279ba5e94eafd82b0ef120dcfae8ba09af4ddc12",
            17_269_302,
            "cdffe6713525ebcd57fa46b0f4cc52d69c9d50a511f4d3dde9d8cd68945e6ced",
        ),
    ],
)
def test_real_catalog_records_reviewed_provenance_and_pending_qualification(
    monkeypatch, tag, release_id, asset_id, commit, size, sha256
):
    pins = {pin.tag: pin for pin in bundle.load_release_pins()}
    assert tag in pins
    pin = pins[tag]
    assert pin.release_id == release_id
    assert pin.asset_id == asset_id
    assert pin.commit == commit
    assert pin.archive_size == size
    assert pin.archive_sha256 == sha256
    assert len(pin.members) == 61
    assert sum(member.link_target is not None for member in pin.members) == 18
    assert pin.license == "MIT"
    assert pin.license_paths == ("LICENSE",)
    assert pin.qualification == "pending"

    monkeypatch.setattr(bundle.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bundle.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(bundle.platform, "mac_ver", lambda: ("13.2.1", (), "arm64"))
    assert not pin.host_supported()
    monkeypatch.setattr(bundle.platform, "mac_ver", lambda: ("13.3", (), "arm64"))
    assert pin.host_supported()
    monkeypatch.setattr(bundle.platform, "machine", lambda: "x86_64")
    assert not pin.host_supported()


def test_pin_round_trip_and_fingerprint_cover_installed_library_bytes(tmp_path):
    pin, _ = make_bundle_archive(tmp_path)
    document = pin.model_dump(mode="json")
    document["members"].reverse()
    assert pin.fingerprint == bundle.ReleasePin.model_validate(document).fingerprint

    library = next(
        entry for entry in document["members"] if entry["path"] == "libllama.1.2.dylib"
    )
    library["sha256"] = "2" * 64
    assert pin.fingerprint != bundle.ReleasePin.model_validate(document).fingerprint


def test_catalog_rejects_unsafe_or_unbounded_link_chains(tmp_path):
    pin, _ = make_bundle_archive(tmp_path)
    for target in ("libllama.dylib", "../other.dylib", "missing.dylib", "LICENSE"):
        document = pin.model_dump(mode="json")
        document["members"][-1]["link_target"] = target
        with pytest.raises(ValueError):
            bundle.ReleasePin.model_validate(document)


def test_catalog_enforces_link_depth_and_counts_alias_copies_against_expansion(
    tmp_path,
):
    pin, _ = make_bundle_archive(tmp_path)
    document = pin.model_dump(mode="json")
    previous = "libllama.1.2.dylib"
    for index in range(9):
        alias = f"extra-alias-{index}.dylib"
        document["members"].append({"path": alias, "link_target": previous})
        previous = alias
    with pytest.raises(ValueError, match="invalid library alias chain"):
        bundle.ReleasePin.model_validate(document)

    document = pin.model_dump(mode="json")
    document["archive_size"] = 12_000
    library = next(
        entry for entry in document["members"] if entry["path"] == "libllama.1.2.dylib"
    )
    library["size"] = 500_000
    with pytest.raises(ValueError, match="expansion limit"):
        bundle.ReleasePin.model_validate(document)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_copies_reviewed_link_chain_and_seals_payload(tmp_path):
    pin, path = _seal_payload(tmp_path)

    assert (path / "LICENSE").read_bytes() == _FILES["LICENSE"]
    assert (path / "LICENSE").stat().st_mode & 0o777 == 0o400
    assert (path / "llama-server").stat().st_mode & 0o777 == 0o500
    assert pin.expanded_size == sum(len(data) for data in _FILES.values()) + 2 * len(
        _FILES["libllama.1.2.dylib"]
    )
    for link in _LINKS:
        copy = path / link
        assert not copy.is_symlink()
        assert copy.stat().st_nlink == 1
        assert copy.read_bytes() == _FILES["libllama.1.2.dylib"]

    executable, stamp = bundle.validate_bundle(pin, path, hash_contents=True)
    assert executable == path / "llama-server"
    published = path.rename(tmp_path / "published")
    assert bundle.validate_bundle(pin, published, hash_contents=False) == (
        published / "llama-server",
        stamp,
    )


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_archive_verified_notification_precedes_payload(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    destination = tmp_path / "bundle"
    observed = []
    bundle.extract_verified_bundle(
        pin,
        archive,
        destination,
        Event(),
        on_verified=lambda: observed.append(destination.exists()),
    )
    assert observed == [False]
    assert (destination / pin.executable).exists()


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_refuses_digest_mismatch_before_making_bundle(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    payload = archive.read_bytes()
    archive.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    destination = tmp_path / "bundle"
    with pytest.raises(bundle.RuntimeBundleError, match="SHA-256"):
        bundle.extract_verified_bundle(
            pin,
            archive,
            destination,
            Event(),
            on_verified=lambda: pytest.fail("The archive digest did not match."),
        )
    assert not destination.exists()


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("/outside", tarfile.REGTYPE),
        (f"{_ROOT}/../outside", tarfile.REGTYPE),
        (f"{_ROOT}/nested/unexpected", tarfile.REGTYPE),
        (f"{_ROOT}/llama-server", tarfile.REGTYPE),
        (f"{_ROOT}/LLaMA-server", tarfile.REGTYPE),
        (f"{_ROOT}/special", tarfile.FIFOTYPE),
        (f"{_ROOT}/special", tarfile.LNKTYPE),
        (f"{_ROOT}/special", tarfile.XHDTYPE),
        (f"{_ROOT}/special", tarfile.GNUTYPE_LONGNAME),
    ],
)
def test_extraction_rejects_invalid_headers_despite_matching_archive_pin(
    tmp_path, name, kind
):
    pin, archive = make_bundle_archive(tmp_path)
    extra = tarfile.TarInfo(name)
    extra.type = kind
    _write_archive(archive, extras=(extra,))
    pin = _repin_archive(pin, archive)
    with pytest.raises(bundle.RuntimeBundleError):
        bundle.extract_verified_bundle(pin, archive, tmp_path / "bundle", Event())
    assert not (tmp_path / "outside").exists()


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_rejects_wrong_declared_size_before_writing(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    _write_archive(archive, server_size=257 * 1024**2)
    pin = _repin_archive(pin, archive)
    destination = tmp_path / "bundle"
    with pytest.raises(bundle.RuntimeBundleError, match="payload member differs"):
        bundle.extract_verified_bundle(pin, archive, destination, Event())
    assert not (destination / pin.executable).exists()


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_rejects_changed_archived_link_target(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    _write_archive(archive, link_target="libllama.1.2.dylib")
    pin = _repin_archive(pin, archive)
    with pytest.raises(bundle.RuntimeBundleError, match="link"):
        bundle.extract_verified_bundle(pin, archive, tmp_path / "bundle", Event())


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
@pytest.mark.parametrize("case", ["truncated", "concatenated", "padding"])
def test_damaged_or_excessive_archive_framing_is_rejected(tmp_path, case):
    pin, archive = make_bundle_archive(tmp_path)
    content = archive.read_bytes()
    if case == "truncated":
        archive.write_bytes(content[:-3])
    elif case == "concatenated":
        archive.write_bytes(content + gzip.compress(b""))
    else:
        archive.write_bytes(
            gzip.compress(gzip.decompress(content) + bytes(1024 * 1024))
        )
    pin = _repin_archive(pin, archive)
    with pytest.raises(bundle.RuntimeBundleError):
        bundle.extract_verified_bundle(pin, archive, tmp_path / "bundle", Event())


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_can_cancel_after_staging_begins(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    destination = tmp_path / "bundle"

    class CancelAfterMkdir(Event):
        def is_set(self):
            return destination.exists()

    with pytest.raises(bundle.RuntimeBundleCancelled):
        bundle.extract_verified_bundle(pin, archive, destination, CancelAfterMkdir())
    assert list(destination.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_extraction_refuses_to_overwrite_existing_directory(tmp_path):
    pin, archive = make_bundle_archive(tmp_path)
    destination = tmp_path / "bundle"
    destination.mkdir(mode=0o700)
    contents = destination / pin.executable
    contents.write_bytes(b"previous")
    with pytest.raises(bundle.RuntimeBundleError):
        bundle.extract_verified_bundle(pin, archive, destination, Event())
    assert contents.read_bytes() == b"previous"


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
def test_installed_tree_detects_changed_library_and_restored_mtime(tmp_path):
    pin, path = _seal_payload(tmp_path)
    _, initial_stamp = bundle.validate_bundle(pin, path, hash_contents=False)
    lib = path / "libllama.1.2.dylib"
    original = lib.stat()
    lib.chmod(0o600)
    lib.write_bytes(b"X" * original.st_size)
    lib.chmod(0o400)
    os.utime(lib, ns=(original.st_atime_ns, original.st_mtime_ns))
    _, replaced_stamp = bundle.validate_bundle(pin, path, hash_contents=False)
    assert replaced_stamp != initial_stamp
    with pytest.raises(bundle.RuntimeBundleError, match="SHA-256"):
        bundle.validate_bundle(pin, path, hash_contents=True)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX private files")
@pytest.mark.parametrize(
    "case", ["extra", "missing", "symlink", "hardlink", "writable"]
)
def test_installed_tree_rejects_additions_missing_files_links_and_write_bits(
    tmp_path, case
):
    pin, path = _seal_payload(tmp_path)
    path.chmod(0o700)
    library = path / "libllama.dylib"
    if case == "extra":
        (path / "an-extra.dylib").touch()
    elif case == "writable":
        library.chmod(0o600)
    else:
        library.unlink()
        if case == "symlink":
            library.symlink_to("libllama.1.2.dylib")
        elif case == "hardlink":
            library.hardlink_to(path / "libllama.1.2.dylib")
    path.chmod(0o500)
    with pytest.raises(bundle.RuntimeBundleError):
        bundle.validate_bundle(pin, path, hash_contents=False)
