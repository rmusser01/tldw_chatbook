---
id: TASK-48314
title: 'Add cross-platform fleet packaging and managed update checks'
status: To Do
assignee: []
created_date: '2026-12-21 12:10'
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
- [ ] #1 Packaging scripts produce reproducible install artifacts for macOS (Homebrew formula + signed `.app` DMG), Linux (`uv tool`/wheel + standalone tarball), and Windows (`winget`/MSI or signed NSIS installer).
- [ ] #2 `tldw-cli --version` prints exact semver + commit hash cleanly without importing Textual or triggering recovery/storage startup.
- [ ] #3 An opt-in, org-configurable release-channel update check notifies users non-blockingly when a newer approved version is available (never phoning home unless explicitly configured/enabled).
- [ ] #4 Packaging smoke tests verify clean installation and `--version` / `--help` execution in fresh isolated environments on macOS, Linux, and Windows.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/428-multi-instance-headless-cli-and-antigravity-interop.md
Reason: Implements the fleet packaging and update-check channel described in ADR-428.
<!-- SECTION:PLAN:END -->
