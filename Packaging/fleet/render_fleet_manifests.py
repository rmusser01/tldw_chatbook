"""Render reproducible macOS Homebrew, Windows winget, and uv fleet install manifests (TASK-48314, ADR-428)."""

from __future__ import annotations

import argparse
from pathlib import Path

_HOMEBREW_TEMPLATE = """class TldwCli < Formula
  include Language::Python::Virtualenv

  desc "Terminal coding-agent & LLM harness (tldw_chatbook)"
  homepage "https://github.com/rmusser01/tldw_chatbook"
  url "{source_url}"
  sha256 "{sha256}"
  license "AGPL-3.0-or-later"

  depends_on "python@3.12"

  def install
    virtualenv_install_with_resources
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


def render_fleet_manifests(
    *,
    output_dir: Path,
    version: str,
    source_url: str,
    source_sha256: str,
    windows_installer_url: str,
    windows_sha256: str,
) -> dict[str, Path]:
    """Write Homebrew formula, winget manifest, and uv install command script."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hb_path = output_dir / "tldw-cli.rb"
    wg_path = output_dir / "TLDW.ChatbookCLI.yaml"
    uv_path = output_dir / "install-uv-fleet.sh"

    hb_path.write_text(
        _HOMEBREW_TEMPLATE.format(
            version=version, source_url=source_url, sha256=source_sha256
        ),
        encoding="utf-8",
    )
    wg_path.write_text(
        _WINGET_TEMPLATE.format(
            version=version,
            windows_installer_url=windows_installer_url,
            windows_sha256=windows_sha256.upper(),
        ),
        encoding="utf-8",
    )
    uv_path.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\nuv tool install --upgrade 'tldw_chatbook=={version}'\ntldw-cli --version\n",
        encoding="utf-8",
    )
    return {"homebrew": hb_path, "winget": wg_path, "uv": uv_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render fleet install manifests")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--windows-installer-url", required=True)
    parser.add_argument("--windows-sha256", required=True)
    args = parser.parse_args()
    render_fleet_manifests(
        output_dir=args.output_dir,
        version=args.version,
        source_url=args.source_url,
        source_sha256=args.source_sha256,
        windows_installer_url=args.windows_installer_url,
        windows_sha256=args.windows_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
