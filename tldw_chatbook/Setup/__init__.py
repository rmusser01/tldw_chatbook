"""The setup core: setup's state and decisions, outside the UI package.

TASK-34100.20 (ADR-217, spec §4.7): the tracks, the resumable draft, the entry
predicates and the exit-route table live here so the first-run corridor, the
"Review your setup" dashboard, single-step sheets and plain-text setup can
share them. Nothing in this package imports Textual or any presentation
module: ``Tests/Architecture/test_setup_core_import_purity.py`` imports every
module here in a fresh interpreter and fails if ``textual`` loads, and
``Tests/Architecture/test_layer_direction.py`` ranks the package with the
domain layer.

Keep this file free of submodule imports. Boot reads the entry predicates
before first paint, so every module this package loads eagerly counts against
the ADR-097 ui-ready census; import the submodule you need directly.
"""
