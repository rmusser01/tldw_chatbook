---
id: TASK-44424
title: The Higgs post-install verifier reports success to the shell after required
  dependency checks fail
status: Done
created_date: 2026-12-02 17:56
priority: medium
references:
- Helper_Scripts/Higgs-Install/verify_higgs_installation.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-01 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

The Higgs core package/serve-engine import succeeds, but a required dependency or application integration check fails. The verifier prints “Installation verification FAILED” yet exits 0. Automation and shell scripts can mark an unusable audio installation successful.

Reached through Docs/Development/TTS/Higgs-Audio-TTS-Guide.md:84 directs installers to execute this script as their post-install verification.. Affected code is main and __main__ at lines 187–232.

Evidence (measured). systems-higgs.py ran the real command under Python -I -S, supplying only a stand-in for the external Higgs engine import. NumPy and other required imports were genuinely absent. With the engine present the script printed FAILED and exited 0. With the engine absent it printed FAILED and exited 1. No model or network access was used.

Smallest improvement. Return the accumulated required-check status from main and pass it to SystemExit. Keep optional model and GPU diagnostics informational.

Related work. Searched verify_higgs_installation, Higgs verification, required dependencies and exit/status across active, Done, archived and draft tasks. The live synthesis validation tasks cover model behavior, not the standalone installation verifier.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A missing dependency after the Higgs engine loads produces a failed diagnostic and a nonzero command exit.
- [x] #2 A failed application integration check also returns nonzero, while all required checks passing returns zero without requiring GPU/model availability.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Test the verifier return status with offline stand-ins for required dependencies and optional hardware.

ADR required: no
ADR path: N/A
Reason: Align installation tooling with the existing package metadata.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The verifier now exits with its required checks' status, including dependency and backend initialization failures. Isolated processes cover missing engine, dependency, integration and constructor failure plus a successful CPU-only, model-free run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
