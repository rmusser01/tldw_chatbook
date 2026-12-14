---
id: TASK-46301
title: Library import's Speaker diarization option stays disabled because scikit-learn is probed as scikit_learn
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - optional-deps
  - library
  - ingest
  - bug
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Library/ingest_capabilities._module_present` maps a PyPI name to its import name through `_PYPI_TO_IMPORT` (line 198-214 on origin/dev 87e7233194) and otherwise replaces `-` with `_` (line 362). The table has no entry for `scikit-learn` (imports as `sklearn`) or `pillow` (imports as `PIL`), so `_module_present("scikit-learn")` asks `find_spec("scikit_learn")`, which never exists.

What the user sees: the audio/video import's "Speaker diarization" checkbox (`depends_on="diarization"`, line 807-813) is disabled with an install hint even when the `diarization` extra is installed. `diarization` is not a registry flag, so `_is_installed` falls back to the packages of `OPTIONAL_FEATURES["diarization"]` (`Utils/optional_deps.py:273-281`: torch, torchaudio, speechbrain, scikit-learn), and the scikit-learn probe is always False. The `chunker` extra (`optional_deps.py:237-245`) lists the same package, so `_is_installed("chunker")` is False too; no dev surface asks for it today (PR #4114's `check_feature_availability` would).

Probe, 2026-12-12, dev's `ingest_capabilities` and `optional_deps` with empty stand-in packages for torch, torchaudio, speechbrain and sklearn on `sys.path` (scikit-learn itself is not installed in any venv here): every module imported, `_is_installed("diarization")` returned False, and True once `"scikit-learn": "sklearn"` was added to the table. In the same venv `find_spec("PIL")` found Pillow while `_module_present("pillow")` returned False.

Other `OPTIONAL_FEATURES` package names the fallback also gets wrong, found while checking:
- `chatterbox-tts` imports as `chatterbox` (`TTS/backends/chatterbox.py:448`);
- `opentelemetry-api` and `opentelemetry-sdk` import as `opentelemetry` (`Metrics/Otel_Metrics.py:33`);
- `nemo-toolkit[asr]` keeps its extras suffix, and the package imports as `nemo`.

Source: local review of PR #4114 (TASK-25704), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With the diarization extra's modules importable, the Speaker diarization option is enabled in Library import
- [ ] #2 Every package name listed in `OPTIONAL_FEATURES` is probed under the module it installs, including scikit-learn, pillow, chatterbox-tts, the opentelemetry packages and a name with an extras suffix
- [ ] #3 A test that makes each affected module importable (stand-in packages are enough) fails on dev and passes with the fix
<!-- AC:END -->
