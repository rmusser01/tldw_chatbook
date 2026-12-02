---
id: TASK-44331
title: The wheel advertises typed Python APIs but installs without a PEP 561 marker
status: Done
created_date: 2026-12-02 17:28
priority: low
references:
- pyproject.toml
assignee:
- '@codex'
updated_date: 2026-12-02 19:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Type-check a downstream import using the staged 0.2.3 wheel and normal installed-package discovery. mypy treats the imported API as Any and can report import-untyped for consumers despite the published “Typing :: Typed” declaration.

Reached through A downstream Python project installs tldw-chatbook and type-checks an import of the annotated public macos_version_ok function from tldw_chatbook.Audio.system_audio_tap.. Affected code is [project].classifiers (line 33) and setuptools package-data declarations.

Evidence (measured). The wheel METADATA has the typed classifier and its installed file inventory contains zero py.typed markers. In a separate venv using the staged wheel files, mypy reported import-untyped for the public function and revealed its type as Any.

Smallest improvement. Ship the PEP 561 marker for each package intended to provide inline types, or align the published classifier with the supported typing contract. Exercise an installed consumer in the release checks.

Related work. Searched py.typed, PEP 561, Typing :: Typed, wheel type markers and type checker support across active, Done, archived and draft tasks. Done TASK-21506 covers release metadata/manifest checks but has no downstream installed-type criterion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A release claiming Typing :: Typed lets an external type checker resolve an annotated public API to its declared signature.
- [x] #2 The staged wheel and wheel rebuilt from the source distribution agree about the public typing contract.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Verify the staged wheel and a wheel rebuilt from its source archive expose the advertised PEP 561 contract to an external type checker.

ADR required: no
ADR path: N/A
Reason: Repair existing release and packaging behavior without changing the release format.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shipped the inline typing marker in the wheel and source archive and required it in both manifest checks. In two fresh consumer environments mypy inferred str from the public API in both the direct wheel and the wheel built from the sdist. Both intentionally wrong int assertions failed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
