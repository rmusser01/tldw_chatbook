---
id: TASK-44735
title: Classify a configuration once before selecting its TOML encoder
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:50'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/config.py:111'
  - 'tldw_chatbook/config.py:151'
  - 'tldw_chatbook/config.py:5141'
  - 'tldw_chatbook/Utils/toml_serialization.py:21'
  - 'tldw_chatbook/Utils/toml_serialization.py:68'
  - Tests/Config/test_toml_codec_import_lifetime.py
  - Tests/Utils/test_toml_serialization.py
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit config-detect (P3).

The ordinary config writer and the optional TOML codec contain identical nested-container predicates. For a document containing a literal backslash-x, config.dumps_cli_config runs both over the same mapping. At 32 and 512 ordinary sibling strings the real dispatch ran two detectors for the special case and one otherwise. Worst-case detector work is two linear walks of N inspected values, versus one; encoding itself is also linear in output bytes.

Share the predicate/decision and let the special encoder accept an already-classified input. Preserve the tested lazy-import boundary, public helper behavior, exact-type handling and original encoder errors.

Related work and boundaries

The import-lifetime test intentionally keeps the special encoder off the ordinary path. TASK-38613 concerns comment round-tripping.

Evidence locations

- tldw_chatbook/config.py:111
- tldw_chatbook/config.py:151
- tldw_chatbook/config.py:5141
- tldw_chatbook/Utils/toml_serialization.py:21
- tldw_chatbook/Utils/toml_serialization.py:68
- Tests/Config/test_toml_codec_import_lifetime.py
- Tests/Utils/test_toml_serialization.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both public encoders round-trip ordinary and literal-backslash-x inputs with the same bytes/errors, including unsupported values, custom mappings and path strings.
- [x] #2 The ordinary config read/save still avoids importing the optional encoder; the special route visits at most one classification walk per serialization, measured at two document sizes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/config.py and add or run the focused regression before modifying production code.
2. Share the predicate/decision and let the special encoder accept an already-classified input. Preserve the tested lazy-import boundary, public helper behavior, exact-type handling and original encoder errors.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: The ordinary config read/save still avoids importing the optional encoder; the special route visits at most one classification walk per serialization, measured at two document sizes.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 19 encoder and subprocess lifetime tests passed. Both public writers make one classification pass at 8 and 2,048 additional values, and ordinary settings saves leave the special encoder unloaded. [Implementation PR #3935](https://github.com/rmusser01/tldw_chatbook/pull/3935).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Utils/test_toml_serialization.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
