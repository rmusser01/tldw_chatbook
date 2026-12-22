"""Render reproducible macOS Homebrew, Windows winget, and uv fleet install manifests (TASK-48314, ADR-428)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from urllib.parse import urlsplit

_SAFE_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[.-]?[A-Za-z0-9]+)*$")
_SAFE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _validate_version(version: str) -> str:
    cleaned = str(version or "").strip()
    if not _SAFE_VERSION_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid release version: {version!r}")
    return cleaned


def _validate_https_url(url: str, *, label: str) -> str:
    cleaned = str(url or "").strip()
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or any(
            ch in ('"', "'", "\n", "\r", " ", "`", "$", "#", "\\", "{", "}", ";")
            or ord(ch) < 0x20
            or ord(ch) == 0x7F
            for ch in cleaned
        )
    ):
        raise ValueError(f"Invalid HTTPS URL for {label}: {url!r}")
    return cleaned


def _validate_sha256(digest: str, *, label: str) -> str:
    cleaned = str(digest or "").strip()
    if not _SAFE_SHA256_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid 64-hex SHA-256 for {label}: {digest!r}")
    return cleaned.lower()


_HOMEBREW_TEMPLATE = """class TldwCli < Formula
  desc "Terminal coding-agent & LLM harness (tldw_chatbook)"
  homepage "https://github.com/rmusser01/tldw_chatbook"
  url "{source_url}"
  sha256 "{sha256}"
  license "AGPL-3.0-or-later"

  depends_on "python@3.12"
  depends_on "uv"

  def install
    system "uv", "venv", libexec, "--python", Formula["python@3.12"].opt_bin/"python3.12"
    system "uv", "pip", "install", "--python", libexec/"bin/python", "."
    bin.install_symlink libexec/"bin/tldw-cli"
  end

  test do
    assert_match "{version}", shell_output("#{{bin}}/tldw-cli --version")
  end
end
"""

_WINGET_TEMPLATE = """PackageIdentifier: TLDW.ChatbookCLI
PackageVersion: {version}
PackageLocale: en-US
Publisher: TLDW Project
PackageName: tldw-cli (tldw_chatbook)
License: AGPL-3.0-or-later
ShortDescription: Terminal coding-agent and LLM harness for macOS, Linux, and Windows.
Installers:
  - Architecture: x64
    InstallerType: nullsoft
    InstallerUrl: {windows_installer_url}
    InstallerSha256: {windows_sha256}
ManifestType: singleton
ManifestVersion: 1.6.0
"""

_LINUX_TARBALL_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail
VERSION="{version}"
TARBALL_URL="{source_url}"
EXPECTED_SHA256="{sha256}"
PREFIX="${{1:-$HOME/.local/tldw-cli}}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
curl -fsSL "$TARBALL_URL" -o "$TMP_DIR/tldw_chatbook.tar.gz"
printf '%s  %s\\n' "$EXPECTED_SHA256" "$TMP_DIR/tldw_chatbook.tar.gz" | sha256sum -c -
python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/pip" install --no-cache-dir "$TMP_DIR/tldw_chatbook.tar.gz"
"$PREFIX/venv/bin/tldw-cli" --version
"""


def render_fleet_manifests(
    *,
    output_dir: Path,
    version: str,
    source_url: str,
    source_sha256: str,
    windows_installer_url: str,
    windows_sha256: str,
    uv_index_url: str | None = None,
) -> dict[str, Path]:
    """Write validated Homebrew, winget, Linux tarball, and uv fleet install manifests."""
    safe_ver = _validate_version(version)
    safe_src_url = _validate_https_url(source_url, label="source_url")
    safe_src_sha = _validate_sha256(source_sha256, label="source_sha256")
    safe_win_url = _validate_https_url(windows_installer_url, label="windows_installer_url")
    safe_win_sha = _validate_sha256(windows_sha256, label="windows_sha256")
    index_flag = ""
    if uv_index_url:
        safe_idx = _validate_https_url(uv_index_url, label="uv_index_url")
        index_flag = f" --index-url '{safe_idx}'"

    output_dir.mkdir(parents=True, exist_ok=True)
    hb_path = output_dir / "tldw-cli.rb"
    wg_path = output_dir / "TLDW.ChatbookCLI.yaml"
    uv_path = output_dir / "install-uv-fleet.sh"
    linux_path = output_dir / "install-linux-tarball.sh"

    hb_path.write_text(
        _HOMEBREW_TEMPLATE.format(
            version=safe_ver, source_url=safe_src_url, sha256=safe_src_sha
        ),
        encoding="utf-8",
    )
    wg_path.write_text(
        _WINGET_TEMPLATE.format(
            version=safe_ver,
            windows_installer_url=safe_win_url,
            windows_sha256=safe_win_sha.upper(),
        ),
        encoding="utf-8",
    )
    uv_path.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\nuv tool install --upgrade{index_flag} 'tldw_chatbook=={safe_ver}'\ntldw-cli --version\n",
        encoding="utf-8",
    )
    linux_path.write_text(
        _LINUX_TARBALL_TEMPLATE.format(
            version=safe_ver, source_url=safe_src_url, sha256=safe_src_sha
        ),
        encoding="utf-8",
    )
    return {
        "homebrew": hb_path,
        "winget": wg_path,
        "uv": uv_path,
        "linux_tarball": linux_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render fleet install manifests")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--windows-installer-url", required=True)
    parser.add_argument("--windows-sha256", required=True)
    parser.add_argument("--uv-index-url", default=None)
    args = parser.parse_args()
    render_fleet_manifests(
        output_dir=args.output_dir,
        version=args.version,
        source_url=args.source_url,
        source_sha256=args.source_sha256,
        windows_installer_url=args.windows_installer_url,
        windows_sha256=args.windows_sha256,
        uv_index_url=args.uv_index_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
