---
id: TASK-38736
title: "An installed wheel's tldw-serve crashes at import: the mobile static assets are not packaged"
status: Done
assignee:
- '@claude'
created_date: 2026-11-04 03:10
updated_date: 2026-12-10 21:10
labels:
- follow-up
- packaging
- web-server
- bug
priority: high
references:
- Tests/Packaging/test_installed_distribution.py
- tldw_chatbook/Web_Server/serve.py
- pyproject.toml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev d204ddce70 (2026-11-03), `Tests/Packaging/test_installed_distribution.py::test_installed_wheel_loaders_entry_points_and_assets_are_immutable` builds and installs the wheel, then runs `tldw-serve --help`, which exits 1. `Web_Server/serve.py:178` reads `_MOBILE_STATIC_ROOT.joinpath("index.html")` at import time, and the wheel does not contain `tldw_chatbook/Web_Server/static/mobile/`, so the import raises FileNotFoundError. Anyone running the served UI from an installed package (rather than a source checkout) cannot start it. It was already red on 2026-10-31.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The built wheel contains every file under tldw_chatbook/Web_Server/static/mobile/ that serve.py and the mobile routes read
- [x] #2 `tldw-serve --help` exits 0 from an installed wheel, and the packaging test passes on dev
- [x] #3 serve.py no longer reads static files at import time, or the task notes say why that read must stay
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the premise on dev 9fc2b5ae5b: find the commit that added `static/mobile/*` to `[tool.setuptools.package-data]`, build the wheel outside the checkout and list its `Web_Server/static/` members against every asset serve.py reads (`_SERVED_STATIC_ROOT`, `_MOBILE_STATIC_ROOT`, `_SERVED_SHELL_ASSETS`, `_MOBILE_STATIC_ASSETS`).
2. Run the packaging tests through run.sh: `test_installed_wheel_loaders_entry_points_and_assets_are_immutable` (runs `tldw-serve --help` from the installed wheel) and the served-static-asset tests; show a red control by dropping a mobile asset from package-data temporarily, then restore.
3. AC #3: decide whether the import-time reads of `served_shell.html` / `mobile/index.html` stay; keep any serve.py change local to those lines (open PR #3345 edits the same area), and record the reason in the notes.
4. Audit the rest of the package for the same defect: every tracked non-.py file under `tldw_chatbook/` and `packages/` that is absent from the built wheel, checked against what runtime code reads; fix only what is in this task's scope, list the rest as follow-ups.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Premise already fixed on dev; no code change.** `623a6db10d` (2026-10-15, ADR-234 `/m` page) added `Web_Server/static/mobile/*` and the import-time read of `mobile/index.html`, but no `package-data` entry (`include-package-data = false`), so every wheel from then on lacked the folder. `7cbd13f275` (2026-11-17, "ci: repair full release qualification prerequisites") added the seven `static/mobile/*` files and `devices.js`/`qrcodegen.js`/`passkeys.js` to `[tool.setuptools.package-data]`, added the same list to both `Packaging/check_manifest.py` sets, and added three artifact tests (`test_built_artifact_contains_served_static_assets`, `test_release_checker_rejects_missing_served_static_asset`, `test_installed_wheel_reads_served_static_assets_without_writes`).

**Evidence on dev 9fc2b5ae5b** (all through `run.sh`, builds outside the checkout):
- AC #1: a wheel built from `git archive HEAD` lists all seven `Web_Server/static/mobile/*` files. Those are every file the mobile routes read: `_MOBILE_STATIC_ASSETS` plus the import-time `index.html`; `index.html` and `manifest.webmanifest` reference only these. The installed-wheel probe also asserts that serve.py's declared asset set (`_SERVED_SHELL_ASSETS` + `_MOBILE_STATIC_ASSETS` + `served_shell.html`) equals the packaged list. So a new asset added to serve.py fails the test until it ships.
- AC #2: `pytest Tests/Packaging/test_installed_distribution.py -k "loaders_entry_points_and_assets_are_immutable or served_static"` gave 31 passed. That run includes `tldw-serve --help` from the installed wheel, built from both the source tree and the sdist. A separate check installed the wheel with `pip install --no-deps --target` into scratch and ran `tldw-serve --help`: rc=0, usage printed, `serve.__file__` resolved inside the install target.
- Red control: I deleted `"static/mobile/index.html"` from package-data for one run, then restored it. That run had 2 failures: `test_built_artifact_contains_served_static_assets[wheel]`, and `test_installed_wheel_loaders_entry_points_and_assets_are_immutable` with `tldw-serve --help` -> `FileNotFoundError: ... target/tldw_chatbook/Web_Server/static/mobile/index.html`. That is this task's original symptom, so the existing tests catch a regression.

**AC #3: why the import-time reads stay** (`_SERVED_SHELL_HTML`, `_MOBILE_PAGE_HTML`):
1. They are package files, not user data. If one is missing, the build is broken. Reading at import fails fast: the error names the missing file before the server binds a port or prints a pairing URL. A lazy read would let the server start and then answer 500 on `/` (the main page) or `/m`.
2. The defect was the packaging list. The import-time read only reported it. The release gates now catch it before shipping: check_manifest's `SERVED_STATIC_RESOURCE_PATHS` for wheel and sdist, plus the three artifact tests above. The red control above shows they work.
3. Only the serve paths import serve.py: the `tldw-serve` entry point and `app_entry`'s lazy `--serve` branch. The TUI never imports it, so the read costs normal startup nothing.
4. Open PR #3345 builds on the same design. It adds three more import-time reads that hash `served_shell.js`, `mobile/app.css` and `mobile/app.js` once per process for cache-busting. Moving these two reads to lazy loading would conflict with that PR's hunks, and its merge would reintroduce import-time reads anyway.

**Audit of the rest of the wheel**: I compared every tracked file under `tldw_chatbook/` and `packages/tldw_profile_core/src/` with the built wheel. All `.py` files ship. 64 non-`.py` files are absent. For each one I grepped runtime code for its name, and checked the directories that code globs (`*.md`, `*.toml`, `*.json`, `*.css`). No runtime reader of any of the 64 exists:
- 40 are Markdown files. Most are developer docs. One is `Chat/User_Dictionaries/test_dict.md`, but the dictionary loader globs the user's data folder, not the package.
- `embedding_configs_examples.toml` is deliberately forbidden in the wheel.
- `custom_pipelines_example.toml` and `rag_config_example.toml` are examples.
- `css/components/stats_screen.css` is a build_css input. `app_entry` rebuilds CSS only in a source tree.
- `css/patterns.json` is read only by UI tests; `pattern_gallery.py` names it in comments only.
- `Third_Party/textual_fspicker/pyproject.toml` is upstream project metadata.
- `Chunking/engine/VENDOR_MANIFEST.toml` is named in a docstring only.
- The `tldw_profile_core` `fixtures/v2`, `claim_meaning/v2` and `evidence_binding/v1` JSON files are read only by that package's own tests (its standalone pyproject ships them).
- A tracked `RAG_Search/.DS_Store` is junk.

So nothing else has this defect. The last two points go in the report as optional follow-ups.

Files: this task file only.
<!-- SECTION:NOTES:END -->
