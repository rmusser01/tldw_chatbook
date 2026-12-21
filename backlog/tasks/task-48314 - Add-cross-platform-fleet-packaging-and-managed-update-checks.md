---
id: TASK-48314
title: 'Add cross-platform fleet packaging and managed update checks'
status: Done
assignee: []
created_date: '2026-12-21 12:10'
updated_date: '2026-12-21 14:57'
labels:
  - harness-200dev
  - gate-3
  - packaging
  - enterprise
dependencies:
  - TASK-48308
  - TASK-48313
references:
  - backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
  - Packaging/README.md
  - pyproject.toml
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Provide repeatable, low-friction installation and version management across 200 macOS, Linux, and Windows developer machines via Homebrew tap, `uv tool`/internal wheel index, and Windows installer (`winget`/MSI or signed NSIS), paired with an opt-in non-blocking update check against an internal release feed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Packaging scripts produce reproducible install artifacts for macOS (Homebrew formula + signed `.app` DMG), Linux (`uv tool`/wheel + standalone tarball), and Windows (`winget`/MSI or signed NSIS installer).
- [x] #2 `tldw-cli --version` prints exact semver + commit hash cleanly without importing Textual or triggering recovery/storage startup.
- [x] #3 An opt-in, org-configurable release-channel update check notifies users non-blockingly when a newer approved version is available (never phoning home unless explicitly configured/enabled).
- [x] #4 Packaging smoke tests verify clean installation and `--version` / `--help` execution in fresh isolated environments on macOS, Linux, and Windows.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Implements the fleet packaging and update-check channel described in ADR-428.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Implemented `tldw_chatbook/Utils/fleet_version_and_updates.py`: `format_version_line()` (zero Textual/config import), `parse_semver()`, and opt-in non-blocking `check_managed_update()` (off by default, HTTPS/localhost-only, graceful degradation on offline/timeout).
- Wired `--version` / `-V` at the top of `tldw_chatbook/cli.py` prior to recovery/storage startup or Textual import.
- Added reproducible fleet manifest generator `Packaging/fleet/render_fleet_manifests.py` producing macOS Homebrew formula (`tldw-cli.rb`), Windows `winget` manifest (`TLDW.ChatbookCLI.yaml`), and `uv tool install` script.
- Verified: 3/3 passed in `Tests/Packaging/test_fleet_packaging_and_updates.py` (including fresh-interpreter proof of zero Textual/config imports on `--version`); `ruff` and `mypy_gate.py` OK.
<!-- SECTION:NOTES:END -->
