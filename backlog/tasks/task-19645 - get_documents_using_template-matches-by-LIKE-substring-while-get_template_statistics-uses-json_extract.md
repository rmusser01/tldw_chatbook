---
id: TASK-19645
title: get_documents_using_template matches by LIKE substring while get_template_statistics uses json_extract
status: Done
assignee:
  - '@claude'
created_date: '2026-08-21'
labels:
  - bug
  - rag
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the same file, `ChunkingInteropService.get_documents_using_template` (`Chunking/chunking_interop_library.py:482`, query at `:498-500`) matches a template by raw substring — `chunking_config LIKE '%"template": "{name}"%'` — while `get_template_statistics` (`:621`) uses `json_extract(chunking_config, '$.template')` on the same column. The LIKE form is fragile (whitespace or key-order variance misses; a name that is a substring of another name can false-positive) and the two readers can disagree about which documents use a template.

Filed from the chunking template parity design spec §11 item 5 (`Docs/superpowers/specs/2026-08-21-chunking-template-parity-design.md`; ADR-078). Re-verified live 2026-08-21 on `origin/dev` (file untouched since the spec's pin). Note: the parity sub-project's PR D adds a new `Media.chunking_config` writer whose shape must satisfy **both** readers (spec §9.2); converging the readers removes that dual constraint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both template lookups in the file use the same structural query (json_extract or equivalent) — no `LIKE '%"template"…'` substring match remains
- [x] #2 A test pins both the match and the non-match: a document stored under template `general` is not returned for `general_v2`, and key-order/whitespace variance in the stored JSON does not change the result
- [x] #3 The documented shape of any `Media.chunking_config` writer is validated against the converged reader (one shape, both queries agree)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-verify on origin/dev: `get_documents_using_template` still matches `chunking_config LIKE '%"template": "<name>"%'` while `get_template_statistics` groups by `json_extract(chunking_config, '$.template')`; this SQLite (3.49.1) raises `malformed JSON` from `json_extract` on a non-JSON row.
2. Write a real-SQLite regression file (`Tests/Chunking/test_template_usage_json_match.py`) that fails on dev: whitespace/key-order variance, `general` vs `general_v2`, `a` vs `ab`, LIKE wildcards and ASCII case, a nested `template` key, an ASCII-escaped name, a malformed row next to a valid one (both readers), and a parity check that both readers agree on every stored shape.
3. Converge both readers on one shared SQL expression: `CASE WHEN json_valid(chunking_config) THEN json_extract(chunking_config, '$.template') END` (CASE, not AND, so a malformed row can never reach `json_extract`); the usage lookup binds the name as a parameter with exact `=`.
4. AC 3: update the two `Media.chunking_config` writers' documented shape (ingest `_persist_chunking_template_columns`, re-chunk `_restamp_auto_chunking_config`) and the writer tests that still validate against the old LIKE spelling, so they state and check the single converged reader.
5. Run the new file, the chunking/ingest/rechunk test files that exercise both readers, the module-size ratchet, ruff gate and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both template-usage readers in `Chunking/chunking_interop_library.py` now share one SQL expression, `_STORED_TEMPLATE_NAME_SQL` = `CASE WHEN json_valid(chunking_config) THEN json_extract(chunking_config, '$.template') END`. `get_documents_using_template` matches it with `= ?` (the name is a bound parameter); `get_template_statistics` groups by it. No `LIKE` remains in the file.

What the old `LIKE '%"template": "<name>"%'` got wrong, each pinned by a test that failed on origin/dev `647f3e6484`: compact separators or extra spaces missed the row; ASCII case was ignored (`general` returned a `General` row); `_`/`%` in the asked-for name were wildcards (`gener_l` returned `general`); a nested `{"options": {"template": ...}}` counted; an ASCII-escaped name (`json.dumps` default) missed. The triage's `a` vs `ab` and the AC's `general` vs `general_v2` were already exact under LIKE (the closing quote is part of the pattern); the test pins them anyway. A non-JSON `chunking_config` row broke both readers on dev: the usage lookup raised `ChunkingTemplateError` (json.loads on a LIKE hit) and the statistics query raised `malformed JSON` inside `json_extract` (SQLite 3.49.1), which its catch-all turned into all-zero statistics. The guard is a `CASE`, not an `AND`, so `json_extract` never sees such a row (lessons-testing-evidence, "a catch-all fallback can hide the mutant"); a mutant without the guard failed 2 of the 6 new tests.

AC 3: the two `Media.chunking_config` writers (`_persist_chunking_template_columns` in `Local_Ingestion/local_file_ingestion.py`, `_restamp_auto_chunking_config` in `Library/library_rechunk_service.py`) documented a dual constraint (default separators and `ensure_ascii=False` load-bearing for the LIKE reader). Their docstrings now state the single shape (valid JSON, top-level string `template`); the code is unchanged. The writer tests (`Tests/Local_Ingestion/test_ingest_template_persistence.py`, `test_ingest_template_resolution.py`) validated against the old LIKE spelling; they now query the converged `$.template` key and call both real readers.

Files: `tldw_chatbook/Chunking/chunking_interop_library.py`, `tldw_chatbook/Local_Ingestion/local_file_ingestion.py` (docstring/comment), `tldw_chatbook/Library/library_rechunk_service.py` (docstring), new `Tests/Chunking/test_template_usage_json_match.py`, and the three writer test files above plus a comment in `Tests/Library/test_library_rechunk_service.py`.

Verified on base origin/dev `647f3e6484` (Windows, private-profile runner): new file 6 failed on dev code, 6 passed with the fix. The six related files (new file, `test_chunking_interop_v7.py`, `test_template_runtime.py`, both ingest template files, `test_library_rechunk_service.py`, `-n 2`): 61 failed/103 passed on dev code and 61 failed/109 passed with the fix, the same failing node set (all `RecoveryRequired: raw_source_selection_changed`, the local profile trap); with a throwaway plugin marking every item `bootstrap_profile`, 170 passed. `Tests/Architecture/test_module_size_ratchet.py` 215 passed; ruff gate (0.16.6) passed; preflight: every check but the known local Canvas Mermaid one (Python 3.12.10 vs 3.12.11).

Not changed: `get_template_statistics` still returns `json_extract` text to Python, so a stored name holding an escaped lone surrogate would fail the UTF-8 decode there (lessons-testing-evidence, TASK-32601); writers cannot produce one (binding a surrogate fails), so it is left alone.
- CI follow-up (2026-12-11): the PR's light-tier smoke ran all four test files it edits; `test_template_usage_json_match.py` passed, and 46 tests in the other three failed in the call phase with `RecoveryRequired: raw_source_selection_changed` (per-test config redirect; TASK-45970's cause), some reported through the chunker as `Error during chunking: raw_source_selection_changed`. `test_ingest_template_resolution.py`, `test_ingest_template_persistence.py` and `test_library_rechunk_service.py` now carry a module `pytestmark = pytest.mark.bootstrap_profile`. Locally with `run_private.py`, those three plus `test_template_usage_json_match.py`: 46 failed before, 104 passed after.
- Review follow-up (2026-12-12): `get_template_statistics` now has `HAVING template_name IS NOT NULL` before its `LIMIT 5`. Before, rows with no top-level template (auto plan rows, method-only configs, non-JSON rows) grouped as NULL inside the limit and were dropped in Python afterwards, so the top five could list four templates; this predates the PR but sits in the query it rewrote. New test `test_rows_without_a_template_never_take_a_top_five_slot` (5 named templates with counts 1-5 plus 9 NULL rows): failed without the `HAVING` line (four templates listed), passes with it. The persistence test's three raw queries now use `_STORED_TEMPLATE_NAME_SQL` (two used the `json_valid ... AND json_extract` form the product comment warns against). A 124-character docstring line in `library_rechunk_service.py` is rewrapped. Private-profile runner, `-n 2`, no plugin: the new file, both ingest-template files, `test_library_rechunk_service.py` and `test_chunking_interop_v7.py` passed 134 of 134; module size ratchet 215 passed; ruff gate passed.
<!-- SECTION:NOTES:END -->
