---
id: TASK-44495
title: The Higgs installers accept Python releases that cannot install Chatbook
status: Done
created_date: 2026-12-02 18:11
priority: medium
references:
- Helper_Scripts/Higgs-Install/install_higgs.sh
- Helper_Scripts/Higgs-Install/install_higgs.bat
- Helper_Scripts/Higgs-Install/verify_higgs_installation.py
- Docs/Development/TTS/Higgs-Audio-TTS-Guide.md
- pyproject.toml
assignee:
- '@codex'
updated_date: 2026-12-02 19:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-04 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

A user follows the documented automated installation with Python 3.11 on either platform, or 3.9 on POSIX. The preflight accepts an interpreter below Chatbook’s >=3.12 floor and starts cloning or installing third-party software before the Chatbook installation can fail. The standalone verifier also prints Python 3.11 as supported.

Reached through Docs/Development/TTS/Higgs-Audio-TTS-Guide.md:40–43 directs users to the two automated installers. The installers subsequently install Chatbook with its Higgs extra.. Affected code is POSIX version check at lines 30–39, Windows version probe at lines 10–16, check_python_version.

Evidence (measured). systems-higgs-python.py ran the exact POSIX preflight with 3.9.5, 3.10.8, 3.11.0 and 3.12.0 version output. Statuses were 0, 1, 0 and 0. The numeric decimal comparison treats 3.9 as greater than 3.11. The actual Python verification function accepted 3.11.0. The Windows script inspects only whether `python --version` succeeds. No external installation was run.

Smallest improvement. Check the interpreter version tuple against the declared Chatbook floor before any clone or package installation, and use the accepted interpreter to run pip. Align the guide and standalone verification text.

Related work. Searched Higgs installer names, preflight, the Python floor and dependency checks across task records. TASK-44424 (SX-01) concerns the exit code after verification has already run. Its acceptance criteria do not address the installer preflight or the supported Python version.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both documented installer entry points reject unsupported interpreters before cloning or installing any dependencies, and accept Python 3.12.
- [x] #2 The standalone verifier and guide report the same minimum version as the package metadata. Offline contract cases include 3.9, 3.11 and 3.12.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use the Python 3.12 floor in both installer preflights, pip invocation and post-install verification. Exercise the preflight before any network or installation step.

ADR required: no
ADR path: N/A
Reason: Align installation tooling with the existing package metadata.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both installers call the same interpreter preflight before cloning and use that interpreter for pip. The guide and verifier require Python 3.12. Offline 3.9 and 3.11 stopped at preflight, while 3.12 reached the next installer step.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
