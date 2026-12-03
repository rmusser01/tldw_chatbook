# TASK-34000.33 polish-2a: Library import Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Library imports get their documents' real titles, local HTML is stored as clean article text, a running folder import can be stopped from its queue header, and the first import's embedding-model download is disclosed instead of painting a Hugging Face warning over the tab bar.

**Architecture:** Two terminal-hygiene fixes first (a private, fd-backed sink in `fd_protection`; a console log handler that stays silent for worker threads while the TUI runs). Then one shared HTML extractor (`Local_Ingestion/html_article_text.py`) used by local files and URLs, and a title/author resolver (`Local_Ingestion/document_titles.py`) applied after the processor has run. The Import canvas gets an honest Enter chip and Start label from pure functions in the boot-resident `Library/library_ingest_state.py` (the controller's own pre-check predicates delegate to the same functions — one source), a registry-level batch cancel rendered as a header button, and a queue-level preparation line decided from the RAG config before the shared service is built (`RAG_Search/model_download_disclosure.py`; building the service is where a fresh profile downloads the model). Every new module is imported lazily from the boot-resident modules that use it.

**Tech Stack:** Python 3.12, Textual 8.2.8, SQLite (`MediaDatabase`), BeautifulSoup + markdownify (core), trafilatura 2.x (`websearch` extra, optional), PyYAML (core), pymupdf (`pdf` extra, tests only), huggingface_hub (`embeddings_rag` extra, probe only), loguru.

**Spec:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a/backlog/tasks/task-34000.33 - Library-import-real-document-titles-clean-local-HTML-cancellable-batches-disclosed-model.md` (the authority). Evidence base: `.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/reverify-33.md` (dev 6d60c2b7b1).

## Global Constraints

- **The spec is the authority.** Acceptance criteria #1–#9 of TASK-34000.33; this plan's task split follows the re-verification dossier's section 7 (T1–T8).
- **Owner ruling 2026-12-03 (T5):** "folders two-step" (amends TASK-34000.20's AC#3 ruling for folders). A single file or URL keeps arm-and-fire with honest chip copy ("enter check, then import"); an armed Enter on a FOLDER never fires — the first Enter shows the forecast with a file count and the chip "enter import N files", and the second Enter imports; there is no Enter chip on a blank field. The same two-step applies to an armed **Start** press on a folder: the first press shows the forecast and the button reads "Import N files"; the second imports.
- **Pre-flight rulings 2026-12-03** (coordinator, on `preflight-2a.md`):
  - **Q1 (T7):** the model downloads INSIDE `_get_service()` (`RAGService.__init__` → `_get_embedding_dimension()` → `create_embedding("test")`), so the disclosure is decided from the RAG config (model name + model cache dir) BEFORE `_get_service()` builds the shared service, and is tested through the real shared-build path (no injected pre-built service), asserting the order line → build → embed → clear. Tests never hit the network: the hub/cache probes and the construction seam (`create_rag_service`, where the model loader runs) are monkeypatched at their real seams.
  - **Q2 (ADR-097):** dev 6d60c2b7b1 measured 2026-12-03 at 425,539 / 427,830 — it passes with 2,291 of headroom. Each task keeps its `adr` run and stops only if the head fails the constant.
  - **Q3 (T1):** add only `from loguru import logger`; `contextmanager` is already imported at `fd_protection.py:18` (re-adding it is F811).
  - **Q4 (T5):** the Enter chip reuses the controller's pre-check predicates (`_library_ingest_preflight_is_current`, `_library_ingest_gate_is_shut_by_the_precheck`) — one source, no copied logic; the User Guide's other "enter check this path" mentions (keyboard paragraph) are updated; the folder two-step covers an armed Start press too, pinned by a test.
  - **Q5 (CI):** trafilatura arms, the file-vs-URL equivalence test, the URL user-title arm and the real-PDF arm skip in PR CI (no `websearch`/`pdf` extra there). They stay, marked "LOCAL EVIDENCE" in their docstrings; the bs4-fallback and real-shape fake-`process_pdf` tests carry every AC#8 item in CI (Task 8's AC#8 evidence step lists which). Task 8.2 races the 0.8 s debounce for the folder Enter and captures the before-check chip in a separate run.
- **TASK-34100.44** (same warning-over-the-tab-bar defect) is implemented here as part of L-33b (Task 2). The final task marks it Done by reference via the backlog CLI, with notes naming TASK-34000.33. **Superseded 2026-12-10: TASK-34100.44 fixed the worker-thread log echo on dev by its own PR (`WorkerQuietTextualHandler` in `Logging_Config.py`, pinned by `Tests/Utils/test_worker_thread_log_echo.py`), so this plan's Task 2 duplicated it; its commits were dropped when the branch was rebased onto dev 2fc70869d4, and TASK-34100.44's task file is dev's.**
- **L-33a sink:** an fd-backed temp file whose contents go to the log on exit, capped at **16 KiB** (`CAPTURED_OUTPUT_LOG_CAP_BYTES = 16 * 1024`); the rest is dropped with a `[truncated N bytes]` line. Never the terminal.
- **L-33c disclosure:** one queue-panel line, naming the model and where it comes from, shown during the download and cleared after. Not a job-row state (the import row is already DONE when indexing runs) and not a toast.
- **Size ratchets — owner standing ruling "expand limits, don't contort code":** a task that needs more lines in a ratcheted file raises that file's row to the measured size with a dated owner-decision comment (date **2026-12-03**, naming TASK-34000.33 and the finding). Rows this plan raises: `tldw_chatbook/UI/Library_Modules/library_ingest_controller.py` (T5, T6, T7; `Tests/Architecture/test_library_modules_size_ratchet.py`), `tldw_chatbook/app.py` (T2, T7; `Tests/Architecture/test_module_size_ratchet.py`), `tldw_chatbook/UI/Screens/library_screen.py` (T5 and T7, +1 line each, 0 methods; `Tests/Architecture/test_screen_size_ratchet.py`). Do not touch `tldw_chatbook/app_ingest_queue.py` at all. `library_screen.py` is touched by exactly two lines, both unavoidable: T5's Start label in the in-place gate updater `_update_library_ingest_gate` (the only code that refreshes the Start button without a recompose) and T7's hand-off in `_build_library_ingest_state` (the only caller of `build_library_ingest_state`).
- **ADR-097 preimport payload budget:** `Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget` — never raise `MAX_PASS_ADDED_LOC` (nor `MAX_PASS_ADDED_MODULES`, nor `MAX_SINGLE_ROUTE_ADDED_LOC`). Dev 6d60c2b7b1 measured 425,539 / 427,830 on 2026-12-03 (passes, 2,291 headroom; ruling Q2). Tasks T3–T7 run it after their change. **If the head fails the constant, the task stops and reports the census line (owner sign-off required); do not edit the budget or the snapshot.**
- **No new module at module scope of a boot-resident or pre-imported module.** The last measured preimport module count was 558 of `MAX_PASS_ADDED_MODULES = 558` (rb32) and the ui-ready census sits at its measured 1042. Every new module in this plan (`html_article_text`, `document_titles`, `model_download_disclosure`) is imported **inside the function that uses it**. Helpers the app needs at boot go into modules already resident (`Logging_Config`, `library_ingest_jobs`, `library_ingest_state`).
- **RED first, read the failure.** Every new test is run before the implementation step and must fail for the reason the step states (the tree is dev 6d60c2b7b1 plus earlier tasks, none of which touch that code). "No tests ran" is a failure: a pass counts only with a printed nonzero count. Real SQLite (tmp-file `MediaDatabase`), no mocks of the code under test (dependency probes and processor boundaries may be faked, with the real return shape). Tests never reach the Hugging Face network: the suite runs with `HF_HUB_OFFLINE=1` (TASK-21562, frozen at import), so disclosure tests monkeypatch `model_download_disclosure._hub_offline` / `_model_cached` and the shared build's construction seam (`RAG_Search.simplified.create_rag_service`, with `active_config.resolve_active_rag_config` — the pair `TestSharedRagServiceLockDeadlock` already patches).
- **CI shape (ruling Q5):** PR CI (dev-light) installs `-e .` only. Tests needing trafilatura or pymupdf (and the `huggingface_hub` cache arm) are kept and labelled **"LOCAL EVIDENCE"** in their docstrings; they run in this venv and in the release workflow. Each AC#8 item must also be pinned by a test that runs in PR CI — the bs4-fallback arm, the real-result-shape fake `process_pdf`, the Pilots and the unit tests — and Task 8 lists the CI pin per item.
- **Do not edit `Tests/UI/test_library_shell.py`** (push-to-dev only, red on dev; the light tier inherits every red of an edited test file and of files importing it). Consequence: the Title placeholder "Defaults to source name" (`library_ingest_canvas.py:1965`, pinned at `test_library_shell.py:27093`) stays as it is; the User Guide explains the title order instead. Edit an existing test file only where this plan says so; put new tests in new files.
- **New Pilot test files** are registered in `scripts/ui_pr_gate_census.txt` with `MINIMUM_FILES` raised to match in `scripts/check_ui_pr_gate_census.py` — done once, in Task 8 (new block after the last floor comment, dated, naming this PR).
- **Fixtures:** the review's HTML and Markdown are rebuilt as files under `Tests/Local_Ingestion/fixtures/import-docs/`. The PDF is **generated at test time** with pymupdf (`pytest.importorskip`): parsing a PDF needs pymupdf anyway (the CI light job installs only `-e .`, so a checked-in PDF would skip there too), generation keeps the metadata under test visible in the test source, and no binary enters git. Task 8 generates the live-verification PDF with the same code.
- **User Guide:** `Docs/User_Guide/library/import-and-export.md` changes with the behaviour, in the task that changes it. Never add a "Verified against" stamp (dev forbids them).
- **Markup (TASK-1513):** a `notify()` that interpolates runtime text passes `markup=False`; a Button label or tooltip never interpolates at the call site (precompute the label on the state object — `scripts/check_markup_interpolation.py` ratchets new sites).
- **Timestamps (ADR-173):** new stored timestamps use `tldw_chatbook.Utils.timestamps.utc_now_iso()`; a new `datetime.now(...).isoformat()` fails `scripts/check_timestamp_writers.py`.
- **Diagnostic inventory:** a task that adds or changes a `logger.*` call runs `python scripts/check_persistent_diagnostic_inventory.py`, **reads the rows it names**, and only then runs it with `--write`, in the same task.
- **Commits:** one or more per task, conventional style (`fix(...)`, `feat(...)`, `test(...)`, `docs(...)`), each message ending with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Stage explicit paths only. Never `git add -A`, never `git stash`, never push.
- **Workspace:** all edits in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a` (branch `fix/task-34000-polish-2a-import`). Tasks 1–7 never launch the app; Task 8 is the live verification, run by the controller.

### Test runner (create once; every task uses it)

Create `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/p2a/t.sh` if it does not exist (`chmod +x`). It is the env and plugin shape of the polish-1 gate recipe (`rb32/gates.sh`):

```zsh
#!/bin/zsh
# p2a test runner: t.sh <ui|nu|plain> <basetemp-name> <pytest args...>
#   ui    -> Tests/UI Pilots (w1b plugin: imports the app, marks UI items bootstrap_profile)
#   nu    -> older non-UI files that trip RecoveryRequired locally (all_bootstrap_plugin)
#   plain -> new non-UI files, CI-shaped (no plugin)
# ROOT=<checkout> runs against another tree (the dev worktree) with its sources first.
WT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a
R=${ROOT:-$WT}
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
S=$WT/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/p2a
mkdir -p $S/cfg $S/xc $S/xd
[[ -f $S/cfg/config.toml ]] || : > $S/cfg/config.toml
mode=$1; name=$2; shift 2
case $mode in
  ui)    PP=$HARN/ptplug:$R:$R/packages/tldw_profile_core/src; PLUG=(-p w1b_bootstrap_plugin) ;;
  nu)    PP=$HARN/ptplug_all:$R:$R/packages/tldw_profile_core/src; PLUG=(-p all_bootstrap_plugin) ;;
  plain) PP=$R:$R/packages/tldw_profile_core/src; PLUG=() ;;
  *) print -u2 "usage: t.sh <ui|nu|plain> <name> <pytest args...>"; exit 2 ;;
esac
cd $R || exit 2
env TLDW_CONFIG_PATH=$S/cfg/config.toml XDG_CONFIG_HOME=$S/xc XDG_DATA_HOME=$S/xd \
  PYTHONDONTWRITEBYTECODE=1 PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring \
  PYTHONPATH=$PP $PY -m pytest "$@" -q -rfE $PLUG -p no:cacheprovider \
  --timeout=600 --rootdir=$R --basetemp=$S/bt-$name
```

Below, `T=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/p2a/t.sh` and `WT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a`.

**Dev worktree for comparing an existing test's red** (create once if missing): `git -C $WT worktree add --detach /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.p2a-dev 6d60c2b7b1`. Run the same id there with `ROOT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.p2a-dev $T ...`. A red that also fails on dev is reported with its id, never "fixed" by editing an unrelated test.

**Static check after each task:** `cd $WT && uvx ruff@0.16.6 check <the .py files you changed> --select F` → `All checks passed!`.

**ADR-097 run (T3–T8):** `$T nu adr -s -p no:xdist Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget` — copy the `PREIMPORT PAYLOAD CENSUS: ...` line into your report.

## Review Focus

1. **Semantic HTML that puts the article's own heading and byline inside `<article><header>`** (and its own `<footer>`): only PAGE-level header/footer are chrome; the heading must survive exactly once. Pinned in Task 3 (`test_an_article_keeps_the_heading_inside_its_own_header`).
2. **Junk document metadata** — a PDF titled "Untitled", "Microsoft Word - draft.docx", a bare file name or whitespace, and `process_document`'s file-name fallback ("report.docx"): the import falls back to the file stem, never stores the junk. Pinned in Task 4 (`test_placeholder_metadata_titles_fall_back_to_the_stem`, `test_meaningful_rejects_placeholders_and_file_names`).
3. **Markdown whose first `#` line is inside a fenced code block, with front matter carrying a list of authors, malformed YAML, a BOM, or a Setext heading:** the title is the real H1 or the front-matter title, never a code comment. Pinned in Task 4 (`test_markdown_title_prefers_front_matter_then_first_h1`).
4. **"Cancel remaining" when nothing is running, and on batches it must not touch** (server, held Research, a batch id that is not a valid widget-id fragment): the receipt fires at once with both counts, and the other batches get no button and no crash. Pinned in Task 6 (`test_cancel_with_nothing_running_settles_at_once`, `test_no_cancel_offer_for_batches_it_must_not_touch`).
5. **No false download claim, and no missed one:** an already-cached model, offline mode, an `openai/` or mock or local-folder model, a shared service that is already built — no line; a half-finished download (config cached, weights not) — line shown; a fresh profile — the line is up before the shared build starts (the build is where the download happens). Pinned in Task 7 (`test_no_disclosure_when_nothing_will_be_fetched`, `test_a_half_downloaded_model_is_still_disclosed`, `test_the_line_is_up_before_the_shared_build_and_cleared_after_the_embed`, `test_a_second_batch_after_the_build_says_nothing`).

---

## Task 1: L-33a — the model-load guard binds a private sink, never the terminal

**Files:**
- Modify: `tldw_chatbook/Utils/fd_protection.py` (imports, new constant + 2 helpers after `_fd_protection_lock` (:59), docstring paragraph, except-branch :143-163, finally :179-200)
- Test: `Tests/Utils/test_fd_protection.py` (append 3 tests + 1 fixture; fix one stale comment at :270-275)

**Interfaces:**
- Consumes: nothing.
- Produces: `fd_protection.CAPTURED_OUTPUT_LOG_CAP_BYTES: int = 16384`; inside `protect_file_descriptors()` a non-fd `sys.stdout`/`sys.stderr` is replaced by one private fd-backed text stream (fd never 1 or 2); on exit its contents are logged once at INFO as `"Output printed while loading a model (kept off the terminal):\n<text>"`, capped, then the stream is closed.

- [ ] **Step 1: Set up the runner and the dev worktree**

Create `t.sh` exactly as in Global Constraints (if missing) and the dev worktree (if missing). Run `$T plain smoke Tests/Utils/test_fd_protection.py` → expect `10 passed` (read the count).

- [ ] **Step 2: Write the failing tests** — append to `Tests/Utils/test_fd_protection.py`:

```python
# --- TASK-34000.33 (L-33a): a non-fd stream is bound to a PRIVATE sink, never
# the terminal's fd 1/2. Textual owns those while the TUI runs, and a
# library's raw print through them was drawn over the screen ("You are
# sending unauthenticated requests to the HF Hub" over the tab bar). ---


@pytest.fixture
def loguru_messages():
    """Messages loguru emits at INFO or above while the fixture is active."""
    from loguru import logger

    seen: list[str] = []
    sink_id = logger.add(
        lambda message: seen.append(message.record["message"]), level="INFO"
    )
    try:
        yield seen
    finally:
        logger.remove(sink_id)


def test_non_fd_streams_are_bound_to_a_private_descriptor_not_the_terminal(
    monkeypatch, capfd
):
    """RED on dev: the guard bound fd 2 itself, so this write reached the terminal."""
    monkeypatch.setattr(sys, "stdout", _NonFdBackedStream())
    monkeypatch.setattr(sys, "stderr", _NonFdBackedStream())

    with _protected_real_stdio():
        with protect_file_descriptors():
            assert sys.stdout.fileno() not in (1, 2)
            assert sys.stderr.fileno() not in (1, 2)
            # Still a real descriptor: subprocess plumbing needs one.
            os.fstat(sys.stderr.fileno())
            sys.stderr.write("LEAKED-ERR from a model load\n")
            sys.stdout.write("LEAKED-OUT from a model load\n")
            sys.stderr.flush()
            sys.stdout.flush()

    out, err = capfd.readouterr()
    assert "LEAKED" not in out + err


def test_what_a_protected_call_printed_goes_to_the_log_bounded(
    monkeypatch, loguru_messages
):
    """Kept -- in the log, capped -- and the private sink is closed on exit."""
    import tldw_chatbook.Utils.fd_protection as fd_protection

    cap = fd_protection.CAPTURED_OUTPUT_LOG_CAP_BYTES
    warning = "Warning: You are sending unauthenticated requests to the HF Hub.\n"
    monkeypatch.setattr(sys, "stdout", _NonFdBackedStream())
    monkeypatch.setattr(sys, "stderr", _NonFdBackedStream())

    with _protected_real_stdio():
        with protect_file_descriptors():
            sink = sys.stderr
            sys.stderr.write(warning)
            sys.stdout.write("x" * (cap + 100))

    assert sink.closed, "the guard leaked its private sink"
    captured = [m for m in loguru_messages if "kept off the terminal" in m]
    assert len(captured) == 1, loguru_messages
    assert "unauthenticated requests to the HF Hub" in captured[0]
    dropped = len(warning.encode("utf-8")) + 100
    assert captured[0].endswith(f"[truncated {dropped} bytes]"), captured[0][-80:]


def test_a_quiet_protected_call_logs_nothing(monkeypatch, loguru_messages):
    monkeypatch.setattr(sys, "stdout", _NonFdBackedStream())
    monkeypatch.setattr(sys, "stderr", _NonFdBackedStream())

    with _protected_real_stdio():
        with protect_file_descriptors():
            pass

    assert not [m for m in loguru_messages if "kept off the terminal" in m]
```

Also update the stale comment inside `test_finally_closes_only_self_created_wrapper_not_a_foreign_stream_left_behind` (:270-275): replace "with its own fdopen(1/2, closefd=False) wrappers" by "with its own private capture sink (TASK-34000.33)". Behaviour of that test is unchanged.

- [ ] **Step 3: Run them and read the failures**

Run: `$T plain t1-red Tests/Utils/test_fd_protection.py -k "private_descriptor or goes_to_the_log or quiet_protected"`
Expected on this tree: `test_non_fd_streams_are_bound...` FAILS with `assert 1 not in (1, 2)` (the guard binds the terminal's fd); `test_what_a_protected_call_printed...` FAILS with `AttributeError: ... has no attribute 'CAPTURED_OUTPUT_LOG_CAP_BYTES'`; `test_a_quiet_protected_call_logs_nothing` passes (a guard; green on dev).

- [ ] **Step 4: Implement** in `tldw_chatbook/Utils/fd_protection.py`

Imports (ruling Q3) — add exactly one line, after the existing `from contextlib import contextmanager` (`:18`, already imported; do NOT add it again — Ruff F811), separated by a blank line as the third-party group:

```python
from loguru import logger
```

After `_fd_protection_lock = threading.Lock()` (:59) add:

```python
#: TASK-34000.33 (L-33a): the most of one protected call's captured output
#: that reaches the log. A model load prints a few warning lines; anything
#: past this is a progress bar or a loop, and the log records how many bytes
#: were dropped instead of carrying them.
CAPTURED_OUTPUT_LOG_CAP_BYTES = 16 * 1024


def _open_capture_sink():
    """Return an owned, fd-backed text stream that is not the terminal.

    A ``tempfile.TemporaryFile`` (it has no name on disk on POSIX), or
    ``os.devnull`` when no temporary file can be made. Both are real
    descriptors this process owns, so closing them on exit is correct.
    """
    import tempfile

    try:
        return tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    except OSError:
        return open(os.devnull, "w")


def _log_captured_output(sink) -> None:
    """Send what a protected call printed to the log, bounded (TASK-34000.33).

    Args:
        sink: The stream ``_open_capture_sink`` returned. A ``devnull`` sink
            (write-only) and an empty one log nothing.
    """
    try:
        if sink.closed or not sink.readable():
            return
        sink.flush()
        size = os.fstat(sink.fileno()).st_size
        if not size:
            return
        sink.buffer.seek(0)
        data = sink.buffer.read(CAPTURED_OUTPUT_LOG_CAP_BYTES)
    except (OSError, ValueError):
        return
    from tldw_chatbook.Utils.log_sanitizer import redact_user_paths

    text = redact_user_paths(data.decode("utf-8", errors="replace")).rstrip()
    dropped = size - len(data)
    if dropped > 0:
        text += f"\n[truncated {dropped} bytes]"
    logger.info(
        f"Output printed while loading a model (kept off the terminal):\n{text}"
    )
```

In the `protect_file_descriptors` docstring, insert this paragraph before the "task-640 item 4" paragraph:

```text
    TASK-34000.33 (L-33a): the non-fd case no longer binds the terminal's
    fd 1/2 at all. Textual owns those descriptors while the TUI runs, and a
    library's raw print through them was drawn over the screen (the
    review's "You are sending unauthenticated requests to the HF Hub"
    across the tab bar). Both names are bound to ONE private, fd-backed
    temporary file instead (``_open_capture_sink``): subprocess plumbing
    still gets a real descriptor, and on exit the text is sent to the log,
    capped at ``CAPTURED_OUTPUT_LOG_CAP_BYTES`` (``_log_captured_output``),
    before the sink -- which this process owns -- is closed.
```

Replace the whole `except (AttributeError, ValueError, OSError):` block (:143-163) with:

```python
            except (AttributeError, ValueError, OSError):
                # stdout/stderr are wrapped/captured or invalid (Textual's
                # capture reports fileno() -1). TASK-34000.33 (L-33a): bind
                # them to a PRIVATE fd-backed sink, never the terminal's fd
                # 1/2 -- see the docstring. The finally below logs what was
                # written, then closes the sink this function owns.
                sink = _open_capture_sink()
                created_out = sink
                created_err = sink
                sys.stdout = sink
                sys.stderr = sink
```

In the `finally:` block, directly after `sys.stdin = original_stdin`, insert:

```python

            # TASK-34000.33: what the protected call printed reaches the log
            # only -- read back here, before the sink is closed below.
            if created_out is not None:
                _log_captured_output(created_out)
```

Leave the existing close logic (`created_out.close()`, and `created_err` only when it is a different object) unchanged.

- [ ] **Step 5: Run the file and the other users**

Run: `$T plain t1 Tests/Utils/test_fd_protection.py Tests/Transcription/test_mlx_whisper_edge_cases.py::TestMLXWhisperEdgeCases::test_file_descriptor_protection`
Expected: all pass (`13 passed` + 1, read the count).
Run: `$T nu t1-voice Tests/Audio/test_parakeet_voice_worker.py -k "another_model_loader"` → passes.

- [ ] **Step 6: Diagnostic inventory**

Run: `cd $WT && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_persistent_diagnostic_inventory.py` → expect drift naming `tldw_chatbook/Utils/fd_protection.py` only. Read the report (and `--statements tldw_chatbook/Utils/fd_protection.py --since HEAD` if it offers it). When it names only this file, run the same command with `--write`, then `$T nu t1-inv Tests/Architecture/test_persistent_diagnostic_inventory.py::test_production_diagnostic_inventory_and_sink_topology_are_unchanged` → passes.

- [ ] **Step 7: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/Utils/fd_protection.py Tests/Utils/test_fd_protection.py --select F` → clean.

```bash
cd $WT && git add tldw_chatbook/Utils/fd_protection.py Tests/Utils/test_fd_protection.py Docs/security/production-diagnostic-inventory.json
git commit -m "fix(logging): keep model-load output off the TUI (TASK-34000.33 L-33a)

protect_file_descriptors() bound a non-fd sys.stdout/stderr to the
terminal's fd 1/2, so a library's raw print during a model load was drawn
over the running TUI. Bind both to one private fd-backed temp file and
log its contents on exit, capped at 16 KiB.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 2: L-33b (+ TASK-34100.44) — worker-thread log records never echo to the terminal while the TUI runs

**Dropped.** Superseded 2026-12-10: TASK-34100.44 fixed the worker-thread log echo on dev by its own PR (`WorkerQuietTextualHandler` in `Logging_Config.py`, pinned by `Tests/Utils/test_worker_thread_log_echo.py`), so this plan's Task 2 duplicated it; its commits were dropped when the branch was rebased onto dev 2fc70869d4, and TASK-34100.44's task file is dev's. This PR keeps L-33a (Task 1's fd sink), L-33c (Task 7's disclosure) and the raw-write carve-out.

---

## Task 3: L-21 — one article extractor for local HTML and URLs

**Files:**
- Create: `tldw_chatbook/Local_Ingestion/html_article_text.py`
- Create: `Tests/Local_Ingestion/fixtures/import-docs/web-page-spaced-repetition.html`
- Create: `Tests/Local_Ingestion/test_html_article_text.py`
- Modify: `tldw_chatbook/Local_Ingestion/local_file_ingestion.py` (HTML branch, :1684-1718)
- Modify: `tldw_chatbook/Local_Ingestion/web_article_ingestion.py` (drop `_BOILERPLATE`/`_strip_boilerplate`/`import re`; :148-181 use the shared extractor)
- Modify: `Docs/User_Guide/library/import-and-export.md` (new table row after "Image imports")

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (used by Task 4):
  - `html_article_text.HtmlArticle` (frozen dataclass): `content: str`, `title: str | None` (`<title>` → `og:title` → first `<h1>` of the article), `author: str | None` (`<meta name="author">` → trafilatura's), `page_title: str | None` (trafilatura's cleaned title; `None` from the fallback), `extractor: str` (`"trafilatura"` | `"fallback"`), `metadata: dict[str, Any]`.
  - `html_article_text.extract_html_article(html: str, *, url: str | None = None, allow_fallback: bool = True) -> HtmlArticle`
  - `html_article_text.ArticleExtractorMissing(RuntimeError)`
  - `html_article_text.strip_boilerplate(text: str) -> str`
  - The local HTML payload carries `payload["metadata"]["html_extractor"]`.
  - Titles are NOT changed in this task: the local HTML title stays the stem and the URL keeps dev's precedence until Task 4.

- [ ] **Step 1: Create the fixture** `Tests/Local_Ingestion/fixtures/import-docs/web-page-spaced-repetition.html` (rebuilt from `Docs/QA/notes-library-ux-review-2026-10-02/verify/nl-vb-8/08-html-reader-160x45.txt`):

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Spaced repetition, explained</title>
  <meta name="author" content="N. Ahmed">
  <meta property="og:title" content="Spaced repetition, explained">
</head>
<body>
  <header>
    <nav><a href="/">Home</a> <a href="/blog">Blog</a> <a href="/about">About us</a></nav>
  </header>
  <main>
    <article>
      <h1>Spaced repetition, explained</h1>
      <p class="byline">By N. Ahmed</p>
      <p>Spaced repetition schedules reviews just before you would forget.</p>
      <h2>Why it works</h2>
      <p>Each successful retrieval strengthens the memory trace.</p>
      <ul>
        <li>Short sessions</li>
        <li>Daily habit</li>
        <li>Honest grading</li>
      </ul>
      <table>
        <tr><th>Interval</th><th>Days</th></tr>
        <tr><td>1</td><td>1</td></tr>
        <tr><td>2</td><td>3</td></tr>
      </table>
    </article>
  </main>
  <aside><p>Related posts you might like</p></aside>
  <footer>
    <nav><p>Site navigation that should be stripped</p></nav>
  </footer>
</body>
</html>
```

- [ ] **Step 2: Write the failing tests** — `Tests/Local_Ingestion/test_html_article_text.py`:

```python
"""TASK-34000.33 (L-21): a local HTML import keeps the article, not the site.

The review's page (``fixtures/import-docs/web-page-spaced-repetition.html``,
rebuilt from ``Docs/QA/notes-library-ux-review-2026-10-02/verify/nl-vb-8/
08-html-reader-160x45.txt``) was stored with its heading twice, its table one
cell per line and its footer navigation at the end -- and that footer then
surfaced in search. Each test runs through trafilatura (the ``websearch``
extra) and through the built-in fallback.

CI shape (TASK-34000.33 ruling Q5): PR CI installs ``-e .`` only, so the
``trafilatura`` arms and ``test_same_page_from_file_and_url...`` are LOCAL
EVIDENCE (this venv, and the release workflow) and skip there. The
``fallback`` arms run everywhere and are the PR-CI pins for AC#2's first
sentence (no chrome, heading once, table rows whole) and for AC#3.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from Tests.Local_Ingestion.test_web_article_ingestion import (
    _allow_public_dns,
    _client_returning,
    _handler_for,
)
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Local_Ingestion.local_file_ingestion import (
    parse_local_file_for_ingest,
    persist_parsed_media,
)
from tldw_chatbook.Local_Ingestion.web_article_ingestion import (
    extract_article_for_ingest,
)
from tldw_chatbook.RAG_Search.ingestion_indexing import media_document
from tldw_chatbook.Utils import optional_deps

FIXTURE = (
    Path(__file__).parent / "fixtures" / "import-docs" / "web-page-spaced-repetition.html"
)
HEADING = "Spaced repetition, explained"
BODY = "Spaced repetition schedules reviews just before you would forget."
BOILERPLATE = (
    "Site navigation that should be stripped",
    "About us",
    "Related posts you might like",
)
ARTICLE_WITH_ITS_OWN_HEADER = """<!doctype html><html><head>
<title>Field notes | Example Blog</title></head><body>
<header><a href="/">Example Blog</a><nav><a href="/a">Archive</a></nav></header>
<main><article>
<header><h1>Field notes on sleep</h1><p>By J. Writer</p></header>
<p>Sleep consolidates what you learned during the day, so a short night undoes study time.</p>
<p>Naps help too, as long as they stay short and early in the afternoon.</p>
</article></main>
<footer>Copyright Example Blog</footer>
</body></html>"""


@pytest.fixture(params=["trafilatura", "fallback"])
def extractor(request, monkeypatch) -> str:
    """Run one extraction arm; the payload's ``html_extractor`` proves which ran.

    The ``trafilatura`` arm is LOCAL EVIDENCE (skips in PR CI).
    """
    if request.param == "trafilatura":
        pytest.importorskip("trafilatura")
    else:
        real = optional_deps.get_safe_import

        def without_trafilatura(module_name, feature_name=None):
            if module_name == "trafilatura":
                return None
            return real(module_name, feature_name)

        monkeypatch.setattr(optional_deps, "get_safe_import", without_trafilatura)
    return request.param


def _parse_fixture(options: dict | None = None) -> dict:
    return parse_local_file_for_ingest(str(FIXTURE), dict(options or {}))


def test_local_html_drops_nav_header_footer_and_aside(extractor):
    payload = _parse_fixture()
    for chrome in BOILERPLATE:
        assert chrome not in payload["content"], (chrome, payload["content"])
    assert BODY in payload["content"]
    assert payload["metadata"]["html_extractor"] == extractor


def test_local_html_main_heading_appears_once(extractor):
    assert _parse_fixture()["content"].count(HEADING) == 1


def test_local_html_table_rows_keep_cells_on_one_line(extractor):
    lines = [line.strip() for line in _parse_fixture()["content"].splitlines()]
    for row in ("| Interval | Days |", "| 1 | 1 |", "| 2 | 3 |"):
        assert row in lines, lines


def test_an_article_keeps_the_heading_inside_its_own_header(extractor, tmp_path):
    """Review Focus 1: only PAGE-level header/footer are chrome."""
    source = tmp_path / "field-notes.html"
    source.write_text(ARTICLE_WITH_ITS_OWN_HEADER, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    assert content.count("Field notes on sleep") == 1, content
    assert "Sleep consolidates" in content
    assert "Copyright Example Blog" not in content
    assert "Archive" not in content


def test_same_page_from_file_and_url_yields_equivalent_text(monkeypatch):
    """AC#2: one extraction, so the same bytes read the same either way.

    LOCAL EVIDENCE (skips in PR CI): URL imports keep requiring trafilatura.
    """
    pytest.importorskip("trafilatura")
    _allow_public_dns(monkeypatch)
    with patch(
        "httpx.Client",
        side_effect=_client_returning(_handler_for(FIXTURE.read_bytes())),
    ):
        from_url = extract_article_for_ingest("https://example.com/spaced-repetition", {})

    from_file = _parse_fixture()

    assert from_url["content"].strip() == from_file["content"].strip()
    assert "| 1 | 1 |" in from_url["content"], "URL imports dropped the table"


def test_search_evidence_from_a_local_html_import_carries_no_boilerplate(
    extractor, tmp_path
):
    """AC#3: chunks, the RAG index document and keyword search all come from
    the stored content, so clean content keeps chrome out of every one."""
    payload = _parse_fixture({"chunk_options": {}})
    chunks = payload["chunks"] or []
    assert chunks, "Chunk content ON must store chunks for an HTML import"
    for chunk in chunks:
        for chrome in BOILERPLATE:
            assert chrome not in chunk["text"], chunk["text"]

    media_db = MediaDatabase(str(tmp_path / "media.db"), client_id="html-evidence")
    try:
        media_id, _uuid, _message = persist_parsed_media(
            payload, media_db, generate_embeddings=False
        )
        document = media_document(media_db.get_media_by_id(media_id))
        for chrome in BOILERPLATE:
            assert chrome not in document["content"]
        rows, total = media_db.search_media_db(
            search_query="stripped", search_fields=["title", "content"]
        )
        assert total == 0, rows
    finally:
        media_db.close_connection()
```

- [ ] **Step 3: Run and read the failures**

Run: `$T plain t3-red Tests/Local_Ingestion/test_html_article_text.py`
Expected (both arms where trafilatura is installed): the drop/heading/table/own-header/evidence tests FAIL showing the nav, footer, `"About us"` or duplicated heading in the content (dev takes the whole document's text); the equivalence test FAILS (`from_url` lacks the table / differs from the file). Not a single "no tests ran".

- [ ] **Step 4: Create `tldw_chatbook/Local_Ingestion/html_article_text.py`**

```python
"""One article-text extraction for local HTML files and fetched web pages.

TASK-34000.33 (L-21). A local ``.html`` import used to keep the WHOLE
document's text, one element per line: the ``<title>`` and the ``<h1>`` (the
heading twice), each table cell on its own line, and the site's navigation
and footer, which then surfaced in search answers and exports. URL imports
went through trafilatura but dropped tables. Both now call
:func:`extract_html_article`, so the same page reads the same either way.

trafilatura (the ``websearch`` extra) does the extraction when installed,
checked through ``optional_deps``. Without it, BeautifulSoup and markdownify
(both core dependencies) strip the same page chrome and keep each table row
on one line. Stdlib-only at import: the parsers load inside the call, which
runs in the parse worker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

#: Elements that are never article text (dropped by both extractors).
_NEVER_TEXT_TAGS: tuple[str, ...] = (
    "head",
    "title",
    "script",
    "style",
    "noscript",
    "template",
    "form",
    "iframe",
    "nav",
    "aside",
)
#: Page chrome only at PAGE level: an article's own ``<header>`` holds its
#: heading and byline, and its own ``<footer>`` belongs to it.
_PAGE_LEVEL_TAGS: tuple[str, ...] = ("header", "footer")
_PRUNE_XPATHS: tuple[str, ...] = (
    "//nav",
    "//aside",
    "//header[not(ancestor::article or ancestor::main)]",
    "//footer[not(ancestor::article or ancestor::main)]",
)
#: trafilatura appends a second "wild text" pass to an article shorter than
#: its MIN_EXTRACTED_SIZE (250 characters): the review's page came back with
#: its paragraphs and table twice. A short page is still a page.
_MIN_EXTRACTED_SIZE = "1"
_BOILERPLATE = re.compile(
    r"^\s*(subscribe now|sign up|share on \w+|follow us|newsletter|read more|"
    r"thanks for reading|advertisement)\b.*$",
    re.IGNORECASE,
)


class ArticleExtractorMissing(RuntimeError):
    """trafilatura is not installed and the caller allowed no fallback."""


@dataclass(frozen=True)
class HtmlArticle:
    """One page's article text and what the page says about itself.

    Attributes:
        content: Markdown article text (headings, lists, ``| a | b |`` table
            rows), page chrome removed. ``""`` when nothing readable exists.
        title: ``<title>``, else ``og:title``, else the article's first
            ``<h1>``; ``None`` when the page has none.
        author: ``<meta name="author">``, else what trafilatura found.
        page_title: trafilatura's cleaned title (site suffix removed);
            ``None`` from the fallback.
        extractor: ``"trafilatura"`` or ``"fallback"``.
        metadata: trafilatura's sitename/hostname/language/date when known.
    """

    content: str
    title: str | None
    author: str | None
    page_title: str | None = None
    extractor: str = "fallback"
    metadata: dict[str, Any] = field(default_factory=dict)


def strip_boilerplate(text: str) -> str:
    """Drop newsletter/share/advert lines and collapse runs of blank lines."""
    lines = [line for line in text.splitlines() if not _BOILERPLATE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_html_article(
    html: str, *, url: str | None = None, allow_fallback: bool = True
) -> HtmlArticle:
    """Extract one page's article text, title and author.

    Args:
        html: The decoded page.
        url: Where the page came from, for trafilatura's metadata only;
            ``None`` for a local file. It never changes the text.
        allow_fallback: ``False`` for URL imports, which keep requiring
            trafilatura (an install hint is the honest answer there) and
            report its empty output as such.

    Returns:
        The article; ``content`` is ``""`` when nothing readable was found.

    Raises:
        ArticleExtractorMissing: trafilatura is unavailable and
            ``allow_fallback`` is ``False``.
    """
    from bs4 import BeautifulSoup

    from ..Utils.optional_deps import get_safe_import

    soup = BeautifulSoup(html, "html.parser")
    head_title = _head_title(soup)
    author = _meta_content(soup, "name", "author")
    _drop_page_chrome(soup)
    root = soup.find("main") or soup.find("article") or soup.body or soup
    first_h1 = root.find("h1")
    title = head_title or _clean(first_h1.get_text(" ") if first_h1 else None)

    trafilatura = get_safe_import("trafilatura")
    if trafilatura is None and not allow_fallback:
        raise ArticleExtractorMissing("trafilatura is not installed")
    if trafilatura is not None:
        try:
            content, page_title, page_author, metadata = _trafilatura_article(
                trafilatura, html, url
            )
        except Exception:
            if not allow_fallback:
                raise
            content, page_title, page_author, metadata = "", None, None, {}
        if content or not allow_fallback:
            return HtmlArticle(
                content=content,
                title=title,
                author=author or page_author,
                page_title=page_title,
                extractor="trafilatura",
                metadata=metadata,
            )
    return HtmlArticle(
        content=_fallback_markdown(root),
        title=title,
        author=author,
        extractor="fallback",
    )


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return " ".join(value.split()) or None


def _meta_content(soup: Any, attribute: str, value: str) -> str | None:
    tag = soup.find("meta", attrs={attribute: value})
    return _clean(tag.get("content") if tag is not None else None)


def _head_title(soup: Any) -> str | None:
    tag = soup.find("title")
    return _clean(tag.get_text(" ") if tag is not None else None) or _meta_content(
        soup, "property", "og:title"
    )


def _drop_page_chrome(soup: Any) -> None:
    """Remove, in place, what is never article text.

    ``decomposed`` guards a tag nested inside one removed earlier in the
    same pass: its attributes are already cleared.
    """
    for tag in soup.find_all(list(_NEVER_TEXT_TAGS)):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all(list(_PAGE_LEVEL_TAGS)):
        if not tag.decomposed and tag.find_parent(["article", "main"]) is None:
            tag.decompose()


def _trafilatura_article(
    trafilatura: Any, html: str, url: str | None
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    from trafilatura.settings import use_config

    config = use_config()
    config.set("DEFAULT", "MIN_EXTRACTED_SIZE", _MIN_EXTRACTED_SIZE)
    content = trafilatura.extract(
        html,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        prune_xpath=list(_PRUNE_XPATHS),
        config=config,
    )
    meta = trafilatura.extract_metadata(html, default_url=url)
    metadata: dict[str, Any] = {}
    if meta is not None:
        metadata = {
            key: getattr(meta, key, None)
            for key in ("sitename", "hostname", "language", "date")
        }
    return (
        strip_boilerplate(content or ""),
        _clean(getattr(meta, "title", None)),
        _clean(getattr(meta, "author", None)),
        metadata,
    )


def _fallback_markdown(root: Any) -> str:
    """Markdown from the cleaned tree, one table row per line (core deps only)."""
    from markdownify import markdownify

    text = markdownify(
        str(root),
        heading_style="ATX",
        bullets="-",
        strip=["a", "img"],
        escape_asterisks=False,
        escape_underscores=False,
    )
    return strip_boilerplate(text)
```

- [ ] **Step 5: Use it in the local HTML branch** — `local_file_ingestion.py`, `elif file_type == "html":` (:1684). Replace from `# For HTML files, we'll extract text content` through the end of that branch's `result = {...}` with:

```python
            # (task-3301) Decoded per the form's Encoding selection -- the
            # old strict-utf-8 open failed the whole job on latin-1 bytes.
            html_content, decode_warnings = _decode_ingest_text(
                read_ingest_file_bytes(file_path), encoding
            )
            # TASK-34000.33 (L-21): the page's article text -- no site
            # navigation, page header/footer or sidebar, the heading once,
            # each table row on one line -- through the extraction a URL
            # import uses, so the same page reads the same either way and
            # search evidence carries no chrome.
            from .html_article_text import extract_html_article

            article = extract_html_article(html_content)

            result = {
                "content": article.content,
                "title": title or file_path.stem,
                "author": author or "Unknown",
                "keywords": keywords,
                "chunks": [],  # produced by the shared text-type tail below
                "analysis": "",
                "warnings": decode_warnings,
                "metadata": {"html_extractor": article.extractor},
            }
```

(The `from bs4 import BeautifulSoup` line, the `soup`/`title_tag` lines and `soup.get_text(...)` go away. `title`/`author` stay dev's until Task 4.)

- [ ] **Step 6: Use it in the URL path** — `web_article_ingestion.py`

Delete `import re`, `_BOILERPLATE` and `_strip_boilerplate` (no other users: `grep -rn "_strip_boilerplate\|_BOILERPLATE" tldw_chatbook Tests` returns nothing else). Replace :148-181 (from `try:\n        import trafilatura` to the end of the function) with:

```python
    from .html_article_text import ArticleExtractorMissing, extract_html_article

    # TASK-34000.33 (L-21): the same extraction a local .html import uses --
    # page chrome pruned, tables kept (they were dropped), Markdown out.
    try:
        article = extract_html_article(body, url=str(final_url), allow_fallback=False)
    except ArticleExtractorMissing as exc:
        raise PermanentIngestError(
            "Web article ingest requires 'trafilatura' -- install with "
            "pip install tldw_chatbook[websearch]"
        ) from exc
    content = article.content
    if not content:
        raise PermanentIngestError(
            f"Couldn't extract article content -- the page may require JavaScript (not supported): {url}"
        )

    md = dict(article.metadata)
    md["ingestion_method"] = "web_article"

    return {
        "content": content,
        "title": (article.page_title or options.get("title") or url),
        "author": (article.author or options.get("author") or "Unknown"),
        "keywords": [],
        "chunks": [],
        "analysis": "",
        "metadata": md,
        "url": canonicalize_url(final_url),
    }
```

In the module docstring, change "``trafilatura`` extracts the main article text, boilerplate lines are stripped" in the function docstring to "``html_article_text.extract_html_article`` extracts the main article text (tables kept, page chrome pruned)".

- [ ] **Step 7: Run green**

`$T plain t3 Tests/Local_Ingestion/test_html_article_text.py` → all pass, both arms (read: 11 passed locally; 5 passed + 6 skipped is the CI-light shape without trafilatura).
Prove the PR-CI shape too (ruling Q5): `$T plain t3-ci Tests/Local_Ingestion/test_html_article_text.py -k fallback` → 5 passed (the fallback arms alone pin AC#2's first sentence and AC#3). If `from Tests.Local_Ingestion.test_web_article_ingestion import ...` fails to resolve (that directory has no `__init__.py`; it relies on a namespace package under `--import-mode=importlib`, which nothing in the repo did before), copy the three helpers into this file instead and say so in your report.
`$T nu t3-li Tests/Local_Ingestion/test_web_article_ingestion.py Tests/Local_Ingestion/test_ingest_option_wiring.py Tests/Local_Ingestion/test_local_file_ingestion.py Tests/Local_Ingestion/test_parse_url_routing.py Tests/Local_Ingestion/test_video_url_provenance.py Tests/Local_Ingestion/test_ingest_import_weight.py Tests/Security/test_tier2_bounded_reads.py` → all pass (the latin1 title test still expects `"latin1"` — Task 4 changes it). Compare any red with the dev worktree before reporting.
ADR-097 run (Global Constraints) → passes; record the census line.

- [ ] **Step 8: User Guide** — `Docs/User_Guide/library/import-and-export.md`, add a row directly after the `| Image imports | ... |` row:

```markdown
| HTML files and web pages | A local `.html` file and a fetched web page are imported the same way: as the page's article text, in Markdown. Site navigation, the page header and footer, and sidebars are left out; the main heading appears once; each table row stays on one line (`| Interval | Days |`). The same page imported from a file and from its URL reads the same. With the `websearch` extra installed this uses trafilatura; without it a built-in reader strips the same page chrome (URL imports still need the extra). |
```

- [ ] **Step 9: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/Local_Ingestion/html_article_text.py tldw_chatbook/Local_Ingestion/local_file_ingestion.py tldw_chatbook/Local_Ingestion/web_article_ingestion.py Tests/Local_Ingestion/test_html_article_text.py --select F` → clean. Inventory checker → no drift expected (no new logger call); if it reports one, read and handle per Global Constraints.

```bash
cd $WT && git add tldw_chatbook/Local_Ingestion/html_article_text.py tldw_chatbook/Local_Ingestion/local_file_ingestion.py tldw_chatbook/Local_Ingestion/web_article_ingestion.py Tests/Local_Ingestion/test_html_article_text.py Tests/Local_Ingestion/fixtures/import-docs/web-page-spaced-repetition.html Docs/User_Guide/library/import-and-export.md
git commit -m "fix(ingest): local HTML keeps the article, not the site (TASK-34000.33 L-21)

Local .html imports stored the whole document one element per line:
the heading twice, tables one cell per line, site navigation and footer
included -- and that chrome surfaced in search. Local files and URLs now
share one extractor (trafilatura when installed, a bs4 + markdownify
fallback otherwise) that prunes page chrome and keeps table rows whole.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 4: L-20 — imports take the document's own title and author

**Files:**
- Create: `tldw_chatbook/Local_Ingestion/document_titles.py`
- Create: `Tests/Local_Ingestion/fixtures/import-docs/article-local-first.md`
- Create: `Tests/Local_Ingestion/test_import_document_titles.py`
- Modify: `tldw_chatbook/Local_Ingestion/local_file_ingestion.py` (defaults block :1130-1131; pdf :1266-1267, document :1288-1289, ebook :1315-1316 overrides; plaintext :1659-1682; HTML result title/author; normaliser :1749-1750; `ingest_local_file` docstring :2277)
- Modify: `tldw_chatbook/Local_Ingestion/web_article_ingestion.py` (title/author precedence)
- Modify: `Tests/Local_Ingestion/test_ingest_option_wiring.py:229-233`
- Modify: `Docs/User_Guide/library/import-and-export.md` (Metadata bullet :112-115)

**Interfaces:**
- Consumes (Task 3): `HtmlArticle.title`, `.author`, `.page_title`; `extract_html_article`.
- Produces: `document_titles.MARKDOWN_SUFFIXES: frozenset[str]`, `UNKNOWN_AUTHOR = "Unknown"`, `entered(value: object) -> str | None`, `meaningful(value: object, *, reject: Collection[str] = ()) -> str | None`, `resolve_title_and_author(result: Mapping[str, Any], *, user_title: str | None, user_author: str | None, fallback_title: str, reject_titles: Collection[str] = ()) -> tuple[str, str]`, `markdown_title_author(text: str) -> tuple[str | None, str | None]`.

- [ ] **Step 1: Create the Markdown fixture** `Tests/Local_Ingestion/fixtures/import-docs/article-local-first.md` (first lines from `verify/nl-vb-8/07-db-imported-rows.txt`). The file's content is everything between the four-backtick fences below; it contains its own three-backtick `text` fence on purpose (a `#` line inside it must never become the title):

````markdown
# The case for local-first software

*By A. Author, 2026*

Local-first software keeps the primary copy of your data on your own
device. The network is an optimisation, not a dependency: you can read,
search and edit with no connection at all.

## Why it matters

When the copy you work on is yours, nothing you wrote disappears because a
service shut down, changed its terms or lost its keys.

```text
# This comment is not a heading
```

## What it asks of an app

Sync is something the app does in the background; reading never waits for it.
````

- [ ] **Step 2: Write the failing tests** — `Tests/Local_Ingestion/test_import_document_titles.py`:

```python
"""TASK-34000.33 (L-20): with Title left blank, an import takes the document's own title.

Dev filled the title with the file stem before any processor ran, and read
processor metadata only as a fallback to that pre-filled value, so a PDF's
Title/Author metadata, a page's <title> and a Markdown file's first heading
never reached the Library. ``process_pdf`` reports title and author ONLY under
``result["metadata"]``; the fakes here use that real shape (the old fakes'
top-level ``title`` is what hid the defect).

CI shape (TASK-34000.33 ruling Q5): the real-PDF test (pymupdf) and the
``url`` arm of the user-wins test (trafilatura) are LOCAL EVIDENCE -- no PR CI
job installs those extras. The real-result-shape fake ``process_pdf`` tests
and the HTML/Markdown tests (HTML through the bs4 fallback there) are the
PR-CI pins for AC#1 / AC#8 "metadata titles".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tldw_chatbook.Local_Ingestion.local_file_ingestion import (
    parse_local_file_for_ingest,
)

# ``document_titles`` is imported inside the three pure-function tests below,
# so on a tree without it the parse-level tests still run and show their RED.

FIXTURES = Path(__file__).parent / "fixtures" / "import-docs"
HTML = FIXTURES / "web-page-spaced-repetition.html"
MARKDOWN = FIXTURES / "article-local-first.md"
PDF_TITLE = "Retrieval practice improves long-term retention"
PDF_AUTHOR = "R. Researcher"


def write_review_pdf(path: Path, *, title: str = PDF_TITLE, author: str = PDF_AUTHOR) -> Path:
    """The review's PDF, generated: one page of text plus Title/Author metadata."""
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Retrieval practice improves long-term retention.", fontsize=12)
    page.insert_text((72, 96), "Testing yourself beats rereading for durable learning.", fontsize=11)
    document.set_metadata({"title": title, "author": author})
    document.save(str(path))
    document.close()
    return path


def _fake_process_pdf(calls: list, *, metadata_title: str = PDF_TITLE, metadata_author: str = PDF_AUTHOR):
    """A ``process_pdf`` stand-in with the REAL result shape.

    ``PDF_Processing_Lib.process_pdf`` resolves ``title_override`` ->
    document metadata -> filename stem and puts title/author ONLY under
    ``metadata``; this mirrors that, and nothing else.
    """

    def fake(**kwargs: Any) -> dict:
        calls.append(kwargs)
        stem = Path(kwargs["filename"]).stem
        return {
            "status": "Success",
            "content": "Retrieval practice improves long-term retention.",
            "keywords": [],
            "chunks": [],
            "analysis": "",
            "error": None,
            "warnings": [],
            "metadata": {
                "title": kwargs["title_override"] or metadata_title or stem,
                "author": kwargs["author_override"] or metadata_author or "Unknown",
                "raw": {"title": metadata_title, "author": metadata_author},
            },
        }

    return fake


def _pdf_stub(tmp_path: Path, name: str = "paper-retrieval-practice.pdf") -> Path:
    source = tmp_path / name
    source.write_bytes(b"%PDF-1.4 stub (process_pdf is faked)")
    return source


def test_blank_title_html_takes_its_title_tag():
    payload = parse_local_file_for_ingest(str(HTML), {})
    assert payload["title"] == "Spaced repetition, explained"
    assert payload["author"] == "N. Ahmed"


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ('<meta property="og:title" content="Open Graph title">', "Open Graph title"),
        ("", "Heading of the article"),
    ],
    ids=["og-title", "first-h1"],
)
def test_blank_title_html_falls_back_to_og_title_then_first_h1(tmp_path, head, expected):
    source = tmp_path / "untitled-page.html"
    source.write_text(
        f"<html><head>{head}</head><body><main><h1>Heading of the article</h1>"
        "<p>Body text that is long enough to be the article.</p></main></body></html>",
        encoding="utf-8",
    )
    assert parse_local_file_for_ingest(str(source), {})["title"] == expected


def test_blank_title_markdown_uses_its_first_h1():
    payload = parse_local_file_for_ingest(str(MARKDOWN), {})
    assert payload["title"] == "The case for local-first software"


def test_blank_title_markdown_prefers_front_matter(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text(
        "---\ntitle: Front matter title\nauthor: F. Author\n---\n# A heading\n\nBody.\n",
        encoding="utf-8",
    )
    payload = parse_local_file_for_ingest(str(source), {})
    assert (payload["title"], payload["author"]) == ("Front matter title", "F. Author")


def test_blank_title_pdf_takes_metadata_title_and_author(tmp_path):
    """RED on dev: title_override was the stem, author 'Unknown'."""
    calls: list = []
    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
        _fake_process_pdf(calls),
    ):
        payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), {})

    assert calls[0]["title_override"] is None
    assert calls[0]["author_override"] is None
    assert (payload["title"], payload["author"]) == (PDF_TITLE, PDF_AUTHOR)


def test_blank_title_pdf_takes_metadata_from_a_real_pdf(tmp_path):
    """LOCAL EVIDENCE (skips in PR CI): the same through the real process_pdf
    and a real PDF -- the contract check for the fake above (needs the pdf extra)."""
    source = write_review_pdf(tmp_path / "paper-retrieval-practice.pdf")
    payload = parse_local_file_for_ingest(str(source), {})
    assert (payload["title"], payload["author"]) == (PDF_TITLE, PDF_AUTHOR)


@pytest.mark.parametrize("kind", ["pdf", "html", "markdown", "url"])
def test_user_entered_title_and_author_always_win(kind, tmp_path, monkeypatch):
    """RED on dev for ``url``: the page's own title beat what the user typed.

    The ``url`` arm is LOCAL EVIDENCE (skips in PR CI: URL imports need
    trafilatura); the other three arms run everywhere.
    """
    options = {"title": "Mine", "author": "Me"}
    if kind == "pdf":
        with patch(
            "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
            _fake_process_pdf([]),
        ):
            payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), options)
    elif kind == "html":
        payload = parse_local_file_for_ingest(str(HTML), options)
    elif kind == "markdown":
        payload = parse_local_file_for_ingest(str(MARKDOWN), options)
    else:
        pytest.importorskip("trafilatura")
        from Tests.Local_Ingestion.test_web_article_ingestion import (
            _allow_public_dns,
            _client_returning,
            _handler_for,
        )

        _allow_public_dns(monkeypatch)
        with patch(
            "httpx.Client",
            side_effect=_client_returning(_handler_for(HTML.read_bytes())),
        ):
            payload = parse_local_file_for_ingest(
                "https://example.com/spaced-repetition", options
            )
    assert (payload["title"], payload["author"]) == ("Mine", "Me")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("plain-notes.txt", "Just text, no title anywhere.\n"),
        ("no-heading.md", "Paragraph only.\n\n## A second-level heading\n"),
        ("bare.html", "<html><body><p>No title, no heading.</p></body></html>"),
    ],
)
def test_filename_stem_is_only_the_last_resort(tmp_path, name, text):
    """Guard (green on dev): no document title -> the file stem, author Unknown."""
    source = tmp_path / name
    source.write_text(text, encoding="utf-8")
    payload = parse_local_file_for_ingest(str(source), {})
    assert payload["title"] == Path(name).stem
    assert payload["author"] == "Unknown"


@pytest.mark.parametrize(
    "junk", ["Untitled", "   ", "Microsoft Word - draft.docx", "paper-retrieval-practice.pdf"]
)
def test_placeholder_metadata_titles_fall_back_to_the_stem(tmp_path, junk):
    """Review Focus 2 (green on dev, which ignored metadata entirely)."""
    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
        _fake_process_pdf([], metadata_title=junk),
    ):
        payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), {})
    assert payload["title"] == "paper-retrieval-practice"


def test_a_document_without_a_title_keeps_the_stem_not_its_file_name(tmp_path):
    """Guard (green on dev): ``process_document`` reports ``os.path.basename``
    when a .docx has no title; that is not a title."""
    source = tmp_path / "report.docx"
    source.write_bytes(b"PK stub (process_document is faked)")

    def fake_process_document(**kwargs: Any) -> dict:
        return {
            "content": "Report body.",
            "title": kwargs["title_override"] or "report.docx",
            "author": kwargs["author_override"] or "Unknown",
            "keywords": [],
            "chunks": [],
            "extraction_successful": True,
        }

    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_document",
        fake_process_document,
    ):
        payload = parse_local_file_for_ingest(str(source), {})
    assert payload["title"] == "report"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("---\ntitle: Front matter title\nauthor: F. Author\n---\n# Heading\n", ("Front matter title", "F. Author")),
        ("# The case for local-first software\n\n*By A. Author, 2026*\n", ("The case for local-first software", None)),
        ("```python\n# not a heading\n```\n\n# Real heading\n", ("Real heading", None)),
        ("Setext title\n============\n\nBody.\n", ("Setext title", None)),
        (chr(0xFEFF) + "---\ntitle: With a BOM\nauthors: [A. One, B. Two]\n---\nBody\n", ("With a BOM", "A. One, B. Two")),
        ("---\ntitle: [unclosed\n---\n# Fallback heading\n", ("Fallback heading", None)),
        ("~~~\n# fenced\n~~~\n## Second level only\n", (None, None)),
        ("No heading at all.\n", (None, None)),
    ],
    ids=["front-matter", "atx", "fenced-hash", "setext", "bom-authors", "bad-yaml", "no-h1", "none"],
)
def test_markdown_title_prefers_front_matter_then_first_h1(text, expected):
    """Review Focus 3."""
    from tldw_chatbook.Local_Ingestion.document_titles import markdown_title_author

    assert markdown_title_author(text) == expected


@pytest.mark.parametrize(
    "value",
    ["Untitled", "untitled document", " ", "Unknown", "draft.docx", "Microsoft Word - draft.docx", "paper.pdf", None, 7],
)
def test_meaningful_rejects_placeholders_and_file_names(value):
    from tldw_chatbook.Local_Ingestion.document_titles import meaningful

    assert meaningful(value) is None


def test_meaningful_keeps_real_titles_and_collapses_whitespace():
    from tldw_chatbook.Local_Ingestion.document_titles import meaningful

    assert meaningful("  Node.js   in practice ") == "Node.js in practice"
    assert meaningful("Retrieval practice", reject=("report.docx",)) == "Retrieval practice"
    assert meaningful("report.docx", reject=("report.docx",)) is None
```

- [ ] **Step 3: Run and read the failures**

Run: `$T plain t4-red Tests/Local_Ingestion/test_import_document_titles.py`
Expected, read one by one: `test_blank_title_html_takes_its_title_tag` gets `'web-page-spaced-repetition'`; the og-title/first-h1 cases get `'untitled-page'`; the Markdown tests get `'article-local-first'` / `'notes'`; `test_blank_title_pdf_takes_metadata...` fails on `title_override == 'paper-retrieval-practice'`; the real-PDF arm gets the stem and `'Unknown'`; the `url` arm of `test_user_entered...` gets the page's title instead of `'Mine'` (the pdf/html/markdown arms pass on dev); the three pure-function tests fail with `ModuleNotFoundError: ...document_titles`. `test_filename_stem_is_only_the_last_resort`, `test_placeholder_metadata_titles...` and `test_a_document_without_a_title...` are guards and pass on dev.

- [ ] **Step 4: Create `tldw_chatbook/Local_Ingestion/document_titles.py`**

```python
"""Choose an imported document's title and author (TASK-34000.33, L-20).

With Title left blank, every import used to be filed under its file name:
the stem was filled in before any processor ran, so a PDF's own Title and
Author metadata, a page's ``<title>`` and a Markdown file's first heading
never got a say. A title or author the user types still always wins; then
the document's own; the file name only when it has none.

Stdlib-only at import (PyYAML loads inside the front-matter read).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from typing import Any

#: Markdown files keep the ``plaintext`` type; these suffixes get a title read.
MARKDOWN_SUFFIXES: frozenset[str] = frozenset({".md", ".markdown"})
UNKNOWN_AUTHOR = "Unknown"
#: What document tools write when they have no real title or author.
_PLACEHOLDERS = frozenset({"untitled", "untitled document", "unknown", "anonymous"})
#: "Microsoft Word - draft.docx", "paper.pdf": a file name, not a title.
_FILE_NAME_TITLE = re.compile(
    r"(?:microsoft (?:word|powerpoint|excel) - )?"
    r"[^\s/\\]+\.(?:pdf|docx?|odt|rtf|txt|md|pptx?|xlsx?|html?|epub)",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_H1 = re.compile(r"^ {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_H1_UNDERLINE = re.compile(r"^ {0,3}=+[ \t]*$")
#: A front-matter block longer than this is not front matter.
_FRONT_MATTER_MAX_LINES = 200
#: A UTF-8 byte-order mark some editors put before the front matter.
_BOM = chr(0xFEFF)


def entered(value: object) -> str | None:
    """What the user typed, trimmed; ``None`` when blank or not text."""
    if not isinstance(value, str):
        return None
    return value.strip() or None


def meaningful(value: object, *, reject: Collection[str] = ()) -> str | None:
    """A document-supplied title or author worth using, whitespace-collapsed.

    Args:
        value: The candidate.
        reject: Values that are not titles for this source (its file name).

    Returns:
        The cleaned text, or ``None`` for non-text, blank, a placeholder
        ("Untitled", "Unknown"), a bare file name ("draft.docx",
        "Microsoft Word - draft.docx") or a value in ``reject``.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if (
        not text
        or text in reject
        or text.casefold() in _PLACEHOLDERS
        or _FILE_NAME_TITLE.fullmatch(text)
    ):
        return None
    return text


def resolve_title_and_author(
    result: Mapping[str, Any],
    *,
    user_title: str | None,
    user_author: str | None,
    fallback_title: str,
    reject_titles: Collection[str] = (),
) -> tuple[str, str]:
    """Pick an import's title and author.

    Order: the user's entry; the processor result's top-level value; its
    ``metadata`` value (``process_pdf`` and ``process_ebook`` report only
    there); then ``fallback_title`` (the file stem, or the URL) and
    ``"Unknown"``.

    Args:
        result: The processor result built by ``parse_local_file_for_ingest``.
        user_title: The form's Title, ``entered()``-trimmed, or ``None``.
        user_author: The form's Author, likewise.
        fallback_title: The last resort.
        reject_titles: Not titles for this source -- its file name with its
            extension, which ``process_document`` reports for a document
            with no title of its own.

    Returns:
        ``(title, author)``.
    """
    metadata = result.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    title = user_title or _first_meaningful(
        (result.get("title"), metadata.get("title")), reject=reject_titles
    )
    author = user_author or _first_meaningful(
        (result.get("author"), metadata.get("author"))
    )
    return title or fallback_title, author or UNKNOWN_AUTHOR


def markdown_title_author(text: str) -> tuple[str | None, str | None]:
    """A Markdown file's own title and author.

    Title: front matter's ``title``, else the first ``#`` heading (ATX, or
    ``===``-underlined) outside fenced code. Author: front matter's
    ``author``/``authors`` (a list is joined with ", ").

    Args:
        text: The decoded file.

    Returns:
        ``(title, author)``; each ``None`` when the file has none.
    """
    front_matter, body = _split_front_matter(text)
    title = meaningful(front_matter.get("title")) or meaningful(_first_h1(body))
    return title, _front_matter_author(front_matter)


def _first_meaningful(
    values: Iterable[object], *, reject: Collection[str] = ()
) -> str | None:
    for value in values:
        text = meaningful(value, reject=reject)
        if text is not None:
            return text
    return None


def _split_front_matter(text: str) -> tuple[dict, str]:
    text = text.lstrip(_BOM)
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, min(len(lines), _FRONT_MATTER_MAX_LINES + 1)):
        if lines[index].strip() in ("---", "..."):
            body = "\n".join(lines[index + 1 :])
            try:
                import yaml

                data = yaml.safe_load("\n".join(lines[1:index]))
            except Exception:  # malformed YAML is not a title source
                return {}, body
            return (data if isinstance(data, dict) else {}), body
    return {}, text


def _first_h1(body: str) -> str | None:
    fence: str | None = None
    previous = ""
    for line in body.splitlines():
        opener = _FENCE.match(line)
        if opener:
            marker = opener.group(1)[0]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            previous = ""
            continue
        if fence is not None:
            continue
        atx = _ATX_H1.match(line)
        if atx:
            return atx.group(1)
        if previous.strip() and _SETEXT_H1_UNDERLINE.match(line):
            return previous.strip()
        previous = line
    return None


def _front_matter_author(front_matter: Mapping[str, Any]) -> str | None:
    for key in ("author", "authors"):
        value = front_matter.get(key)
        if isinstance(value, (list, tuple)):
            names = (
                meaningful(item.get("name") if isinstance(item, Mapping) else item)
                for item in value
            )
            value = ", ".join(name for name in names if name)
        elif isinstance(value, Mapping):
            value = value.get("name")
        author = meaningful(value)
        if author:
            return author
    return None
```

- [ ] **Step 5: Wire `parse_local_file_for_ingest`** (`local_file_ingestion.py`)

Replace the defaults lines

```python
    # Set default values
    if title is None:
        title = raw_source if is_url else file_path.stem
```

with:

```python
    # TASK-34000.33 (L-20): what the user typed, or None. The document's own
    # title (PDF metadata, <title>, front matter / first H1) is read from the
    # processor's result by the normaliser below; the file name is only the
    # last resort. Image, audio and video processors still receive ``title``
    # (the user's, or the stem) as before.
    from .document_titles import (
        MARKDOWN_SUFFIXES,
        entered,
        markdown_title_author,
        resolve_title_and_author,
    )

    user_title = entered(options.get("title"))
    user_author = entered(options.get("author"))
    # Set default values
    title = user_title or (raw_source if is_url else file_path.stem)
```

In the `pdf`, `document` and `ebook` processor calls change `title_override=title,` → `title_override=user_title,` and `author_override=author,` → `author_override=user_author,` (three places each; leave the image call as it is).

Plaintext branch — replace its `result = {...}` with:

```python
            # TASK-34000.33 (L-20): a Markdown file's own title (front matter,
            # else its first H1) and front-matter author; None for plain text.
            md_title = md_author = None
            if file_path.suffix.lower() in MARKDOWN_SUFFIXES:
                md_title, md_author = markdown_title_author(content)

            # Simple result structure for plaintext
            result = {
                "content": content,
                "title": md_title,
                "author": md_author,
                "keywords": keywords,
                "chunks": [],
                "analysis": "",
                "warnings": decode_warnings,
            }
```

HTML branch (Task 3's `result`): `"title": title or file_path.stem,` → `"title": article.title,` and `"author": author or "Unknown",` → `"author": article.author,`.

Normaliser — replace

```python
        extracted_title = result.get("title", title)
        extracted_author = result.get("author", author or "Unknown")
```

with:

```python
        # TASK-34000.33 (L-20): a user-entered Title/Author always wins; then
        # the document's own (the result's top level, then ``metadata`` --
        # where process_pdf and process_ebook put them); the file stem (or
        # the URL) and "Unknown" last.
        extracted_title, extracted_author = resolve_title_and_author(
            result,
            user_title=user_title,
            user_author=user_author,
            fallback_title=raw_source if is_url else file_path.stem,
            reject_titles=() if is_url else (file_path.name,),
        )
```

`ingest_local_file` docstring (:2277): `title: Optional title override (defaults to filename)` → `title: Optional title override (defaults to the document's own title -- PDF metadata, <title>, Markdown front matter or first heading -- then the file name)`.

- [ ] **Step 6: URL precedence** — `web_article_ingestion.py` return dict:

```python
    from .document_titles import UNKNOWN_AUTHOR, entered, meaningful

    ...
        # TASK-34000.33 (L-20): what the user typed always wins; then the
        # page's own title (trafilatura's, site suffix removed, else
        # <title>/og:title/first h1); the URL last.
        "title": (
            entered(options.get("title"))
            or meaningful(article.page_title)
            or meaningful(article.title)
            or url
        ),
        "author": (
            entered(options.get("author"))
            or meaningful(article.author)
            or UNKNOWN_AUTHOR
        ),
```

(the import goes next to the `html_article_text` import inside the function). Docstring `options:` line → "Ingest options. A ``title``/``author`` the user entered wins over the page's own."

- [ ] **Step 7: Update the stem pin** — `Tests/Local_Ingestion/test_ingest_option_wiring.py:229-233`, replace the NOTE comment and assert with:

```python
        # TASK-34000.33 (L-20): with Title blank, the page's own <title>.
        assert payload["title"] == "Résumé"
```

- [ ] **Step 8: Run green**

`$T plain t4 Tests/Local_Ingestion/test_import_document_titles.py Tests/Local_Ingestion/test_html_article_text.py` → all pass (read the count; the real-PDF and url arms run locally).
PR-CI shape (ruling Q5): `$T plain t4-ci Tests/Local_Ingestion/test_import_document_titles.py -k "not real_pdf and not url"` → all pass. Those are the AC#1 pins PR CI runs: the PDF through the real-result-shape fake, Markdown, and HTML (an HTML title always comes from BeautifulSoup — `_head_title`/first `<h1>` — whichever extractor produces the text, so these tests hold without trafilatura).
`$T nu t4-li Tests/Local_Ingestion/test_ingest_option_wiring.py Tests/Local_Ingestion/test_ingest_parse_worker.py Tests/Local_Ingestion/test_local_file_ingestion.py Tests/Local_Ingestion/test_web_article_ingestion.py Tests/Local_Ingestion/test_parse_url_routing.py Tests/Local_Ingestion/test_batch_ingest_concurrency.py Tests/Local_Ingestion/test_transcribe_cpp_ingestion.py Tests/Local_Ingestion/test_video_url_provenance.py Tests/Local_Ingestion/test_book_ingestion_chunking.py` → all pass (compare reds with the dev worktree).
ADR-097 run → passes; record the line.

- [ ] **Step 9: User Guide** — Metadata bullet (`import-and-export.md` :112-115) becomes:

```markdown
- **Metadata** — three persistently labeled fields: "Title (optional)",
  "Author (optional)", and "Keywords (optional)". Example/default guidance
  remains in the placeholders while the labels survive entered values.
  These apply to everything in the import. Leave Title blank and each file
  takes its own: a PDF's document title (and, with Author blank too, its
  author), a web page's `<title>` (or its og:title, or its first heading),
  a Markdown file's front-matter title or first `#` heading. The file name
  is used only when the document has none, and a Title or Author you type
  always wins.
```

- [ ] **Step 10: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/Local_Ingestion/document_titles.py tldw_chatbook/Local_Ingestion/local_file_ingestion.py tldw_chatbook/Local_Ingestion/web_article_ingestion.py Tests/Local_Ingestion/test_import_document_titles.py --select F` → clean.

```bash
cd $WT && git add tldw_chatbook/Local_Ingestion/document_titles.py tldw_chatbook/Local_Ingestion/local_file_ingestion.py tldw_chatbook/Local_Ingestion/web_article_ingestion.py Tests/Local_Ingestion/test_import_document_titles.py Tests/Local_Ingestion/fixtures/import-docs/article-local-first.md Tests/Local_Ingestion/test_ingest_option_wiring.py Docs/User_Guide/library/import-and-export.md
git commit -m "fix(ingest): imports take the document's own title and author (TASK-34000.33 L-20)

The title was set to the filename stem before any processor ran, and
process_pdf's metadata title/author (reported only under result['metadata'])
were never read. Resolve after the processor: user entry, then the
document's own (PDF metadata, <title>/og:title/first h1, Markdown front
matter/first H1), the stem last. URL imports now let the user's Title win.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 5: L-30a — the Enter chip and the Start label say what the press does; a folder's first press shows its count

**Owner ruling 2026-12-03: folders two-step (amends TASK-34000.20's AC#3 ruling for folders).** Ruling Q4 extends it to an armed Start press, and requires the chip to reuse the controller's pre-check predicates (one source).

**Files:**
- Modify: `tldw_chatbook/Library/library_ingest_state.py` (new pure functions + constants before `def build_library_ingest_state(` (:2883); `LibraryIngestCanvasState.start_label` after `analyze_skipped_running` (:1890); `start_label` computed after `start_enabled = (...)` (:3261-3270) and passed into the returned state)
- Modify: `tldw_chatbook/Library/ingest_types.py` (new `PreflightResult.source_is_folder`)
- Modify: `tldw_chatbook/Library/ingest_preflight.py` (`analyze_path` sets it)
- Modify: `tldw_chatbook/UI/Library_Modules/library_ingest_controller.py` (imports :469-481; `_library_ingest_shortcuts_for_current_state` :976-1009; `_resync_library_ingest_footer` :1011-1047; keystroke handler :1697; `_apply_library_ingest_preflight_result` :2188; `_library_ingest_preflight_is_current` :2431-2443; `_library_ingest_gate_is_shut_by_the_precheck` :2450-2470; `stale_path_problem` in `_submit_library_ingest_form` :2502-2506)
- Modify: `tldw_chatbook/Widgets/Library/library_ingest_canvas.py` (Start button label, :2055-2061)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (+1 line in `_update_library_ingest_gate`, :19803)
- Create: `Tests/Library/test_library_ingest_enter_hint.py`
- Create: `Tests/UI/test_library_ingest_enter_chip.py`
- Modify (amend 34000.20/32364 pins): `Tests/UI/test_library_ingest_keyboard.py` (:266-270 and the F1 test's `assert "enter" in keys`), `Tests/UI/test_library_crit10_media_rows.py` (`_ingest_enter_label` + two tests), `Tests/UI/test_library_ingest_tilde_path_and_enter_waits_extended.py` (:341-346 docstring, :373-410 test)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (controller row :309), `Tests/Architecture/test_screen_size_ratchet.py` (library_screen row :1765)
- Modify: `Docs/User_Guide/library/import-and-export.md` (pre-check bullet :67-75; "Start import" table row :294; keyboard paragraph :453-468)

**Interfaces:**
- Consumes: nothing from Tasks 1–4.
- Produces (all in `tldw_chatbook.Library.library_ingest_state`, boot-resident — no new module): `ENTER_CHECK_THEN_IMPORT = "check, then import"`, `ENTER_CHECK_AGAIN_THEN_IMPORT = "check again, then import"`, `ENTER_CHECK_FOLDER_AGAIN = "check again"`, `ENTER_START_IMPORT = "start import"`, `START_IMPORT_LABEL = "Start import"`, `enter_import_files_label(count: int) -> str`, `start_import_files_label(count: int) -> str`, `folder_import_count(forecast, preflight) -> int`, `ingest_precheck_is_current(form: LibraryIngestFormState) -> bool`, `ingest_verdict_is_path_problem(form: LibraryIngestFormState) -> bool`, `ingest_gate_shut_by_the_precheck(state: LibraryIngestCanvasState) -> bool`, `ingest_enter_hint(*, path: str, precheck_current: bool, rechecks: bool, start_enabled: bool, source_is_folder: bool, import_count: int) -> str | None`, `LibraryIngestCanvasState.start_label: str = "Start import"`; `PreflightResult.source_is_folder: bool = False`; controller `_library_ingest_shortcuts_for_current_state(self, state: Any = None)`, `_resync_library_ingest_footer(self, state: Any = None)`, `_library_ingest_gate_is_shut_by_the_precheck(self, state: Any = None)` — the controller predicates now delegate to the pure functions, and the chip calls the controller predicates.

- [ ] **Step 1: Write the failing unit tests** — `Tests/Library/test_library_ingest_enter_hint.py`:

```python
"""TASK-34000.33 (L-30a): the Enter chip and the Start label name what THIS press does.

Owner ruling 2026-12-03 (folders two-step): a file or URL keeps arm-and-fire
("check, then import"); a folder's armed press -- Enter or Start -- only
checks and shows its file count ("import N files" / "Import N files"); a
blank field has no Enter chip. The predicates are the ones a submit obeys
(the controller delegates to them), so the footer cannot drift from Enter.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Library.ingest_preflight import analyze_path
from tldw_chatbook.Library.ingest_types import PreflightResult
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
    ingest_enter_hint,
    ingest_precheck_is_current,
    ingest_verdict_is_path_problem,
)


def _verdict(**fields) -> PreflightResult:
    base = dict(
        type_groups={"generic": ["/x/a.md"]},
        warnings=[],
        errors=[],
        total_size=10,
        truncated=False,
        total_files=1,
    )
    base.update(fields)
    return PreflightResult(**base)


def _hint(**fields) -> str | None:
    base = dict(
        path="/x/a.md",
        precheck_current=True,
        rechecks=False,
        start_enabled=True,
        source_is_folder=False,
        import_count=1,
    )
    base.update(fields)
    return ingest_enter_hint(**base)


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (dict(path=""), None),
        (dict(path="   "), None),
        (dict(precheck_current=False), "check, then import"),
        (dict(precheck_current=False, source_is_folder=True), "check, then import"),
        (dict(), "start import"),
        (dict(source_is_folder=True, import_count=3), "import 3 files"),
        (dict(source_is_folder=True, import_count=1), "import 1 file"),
        (dict(rechecks=True, start_enabled=False), "check again, then import"),
        (dict(rechecks=True, start_enabled=False, source_is_folder=True), "check again"),
        (dict(start_enabled=False), None),
    ],
    ids=[
        "blank", "whitespace", "no-verdict-file", "no-verdict-folder", "file-open",
        "folder-open", "folder-of-one", "path-problem", "folder-refused", "gate-shut-otherwise",
    ],
)
def test_the_enter_chip_names_what_this_press_does(fields, expected):
    assert _hint(**fields) == expected


def _form(path: str, preflight=None, *, checking=False, described=None) -> LibraryIngestFormState:
    form = LibraryIngestFormState()
    form.path = path
    form.preflight = preflight
    form.preflight_checking = checking
    form.preflight_path = path.strip() if described is None else described
    return form


def test_the_shared_predicates_read_the_form_echo():
    assert ingest_precheck_is_current(_form("/x/a.md", _verdict())) is True
    assert ingest_precheck_is_current(_form("/x/a.md")) is False
    assert ingest_precheck_is_current(_form("/x/a.md", _verdict(), checking=True)) is False
    assert ingest_precheck_is_current(_form("/x/b.md", _verdict(), described="/x/a.md")) is False
    assert ingest_verdict_is_path_problem(_form("/x/a.md", _verdict(path_invalid=True))) is True
    assert ingest_verdict_is_path_problem(_form("/x/a.md")) is False


def test_the_start_label_counts_files_only_on_a_current_open_folder_verdict():
    """Owner ruling (Q4): Start reads "Import N files" once a folder's count is known."""
    folder = _verdict(
        source_is_folder=True,
        total_files=3,
        type_groups={"generic": ["/x/a.md", "/x/b.md", "/x/c.md"]},
    )
    assert build_library_ingest_state((), form=_form("/x", folder)).start_label == "Import 3 files"
    stale = _form("/x", folder, described="/elsewhere")
    assert build_library_ingest_state((), form=stale).start_label == "Start import"
    assert build_library_ingest_state((), form=_form("/x/a.md", _verdict())).start_label == "Start import"
    assert build_library_ingest_state((), form=_form("")).start_label == "Start import"


def test_the_precheck_marks_a_folder_as_a_folder(tmp_path):
    (tmp_path / "a.md").write_text("# A\n", encoding="utf-8")
    assert analyze_path(str(tmp_path), probe_url=False).source_is_folder is True
    assert analyze_path(str(tmp_path / "a.md"), probe_url=False).source_is_folder is False
```

Run: `$T plain t5-red Tests/Library/test_library_ingest_enter_hint.py` → collection ERROR `ImportError: cannot import name 'ingest_enter_hint' from ...library_ingest_state` (stated reason: no honest-chip rule exists).

- [ ] **Step 2: Write the failing Pilot tests** — `Tests/UI/test_library_ingest_enter_chip.py`:

```python
"""TASK-34000.33 (L-30a): the Import footer's Enter chip and the Start label are honest, at 160x45.

Owner ruling 2026-12-03 (folders two-step, amending TASK-34000.20's AC#3 for
folders; extended to Start by ruling Q4): a single file keeps arm-and-fire
with the chip "check, then import"; a folder's first press -- Enter or Start
-- only checks and shows its file count ("import N files" / "Import N
files"), and the second imports; a blank field has no Enter chip. The review
saw "enter check this path" while Enter imported a 60-file folder.
"""

from __future__ import annotations

import pytest
from textual.widgets import Button

from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import (
    EXISTING,
    _gate_precheck,
    _home_with_fixture,
    _import_canvas,
    _painted,
    _type_path,
    _wait_for_precheck,
)
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Widgets.AppFooterStatus import AppFooterStatus

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)


def _enter_chip(screen) -> str | None:
    """The footer's Enter description, or None when no Enter chip is shown."""
    for part in screen.query_one(AppFooterStatus).shortcut_text.split(" | "):
        if part.startswith("enter "):
            return part[len("enter "):]
    return None


def _start_label(screen) -> str:
    return str(screen.query_one("#library-ingest-start", Button).label)


def _open(tmp_path, monkeypatch, *, gated: bool):
    submitted: list = []
    toasts: list[str] = []
    gate = _gate_precheck(monkeypatch) if gated else None
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    return submitted, toasts, gate, host


def _bulk3(tmp_path, monkeypatch):
    """A three-file folder under a ``~`` path, so ``_gate_precheck`` can hold its check."""
    _home_with_fixture(tmp_path, monkeypatch)
    folder = tmp_path / "fixtures" / "bulk3"
    folder.mkdir()
    for n in range(3):
        (folder / f"note-{n}.md").write_text(f"# Note {n}\n\nBody {n}.\n", encoding="utf-8")
    return folder


async def test_a_blank_path_has_no_enter_chip(tmp_path, monkeypatch):
    """RED on dev: "enter check this path" with nothing to check."""
    submitted, toasts, _gate, host = _open(tmp_path, monkeypatch, gated=False)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _wait_for_condition(
            pilot,
            lambda: "esc back" in screen.query_one(AppFooterStatus).shortcut_text,
            timeout=10.0,
            message="the Import footer never registered",
        )
        assert _enter_chip(screen) is None


async def test_the_enter_chip_follows_each_keystroke_before_any_check(tmp_path, monkeypatch):
    """RED on dev: the chip still named the blank field's action (stale until the check)."""
    _home_with_fixture(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        path_input = await _wait_for_selector(screen, pilot, "#library-ingest-path")

        await _type_path(screen, pilot, EXISTING)

        # The check is held, so only the keystroke itself can have moved it.
        assert screen._ingest_state.form.preflight is None
        assert screen.focused is path_input
        assert _enter_chip(screen) == "check, then import"

        gate.set()
        await _wait_for_precheck(screen, pilot)
        await _wait_for_condition(
            pilot,
            lambda: _enter_chip(screen) == "start import",
            timeout=10.0,
            message=lambda: f"chip after the check: {_enter_chip(screen)!r}",
        )
        assert submitted == []


async def test_enter_imports_only_when_its_chip_promised_an_import(tmp_path, monkeypatch):
    """AC#4. RED on dev: Enter imported while the chip read "check this path"."""
    handbook = _home_with_fixture(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, EXISTING)

        chip_at_press = _enter_chip(screen)
        await pilot.press("enter")
        gate.set()
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="Enter on an existing file never imported (arm-and-fire)",
        )

        assert chip_at_press is not None and "import" in chip_at_press, (
            f"Enter imported while its chip said {chip_at_press!r}"
        )
        assert submitted[0]["source_path"] == str(handbook)
        assert toasts == []


async def test_a_folder_shows_its_file_count_and_the_second_enter_imports(tmp_path, monkeypatch):
    """AC#4, owner ruling. RED on dev: the first Enter imported the folder."""
    folder = _bulk3(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, "~/fixtures/bulk3")

        await pilot.press("enter")
        gate.set()
        await _wait_for_precheck(screen, pilot)
        await pilot.pause(0.5)
        assert submitted == [], "the first Enter imported a folder before its file count was on screen"

        assert screen._ingest_state.form.preflight.source_is_folder is True
        await _wait_for_condition(
            pilot,
            lambda: _enter_chip(screen) == "import 3 files",
            timeout=10.0,
            message=lambda: f"chip after the folder check: {_enter_chip(screen)!r}",
        )
        assert "3 files ·" in _painted(host), "the folder's file count is not on screen"

        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second Enter did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []


async def test_an_armed_start_press_on_a_folder_shows_the_count_and_the_next_press_imports(
    tmp_path, monkeypatch
):
    """Ruling Q4: the folder two-step covers an armed Start press too.

    RED on dev: the armed Start press imported the folder when its check landed.
    """
    folder = _bulk3(tmp_path, monkeypatch)
    submitted, toasts, gate, host = _open(tmp_path, monkeypatch, gated=True)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, "~/fixtures/bulk3")
        assert _start_label(screen) == "Start import"

        screen.query_one("#library-ingest-start", Button).press()
        await pilot.pause()
        gate.set()
        await _wait_for_precheck(screen, pilot)
        await pilot.pause(0.5)
        assert submitted == [], "the armed Start press imported a folder before its count was shown"

        await _wait_for_condition(
            pilot,
            lambda: _start_label(screen) == "Import 3 files",
            timeout=10.0,
            message=lambda: f"Start label after the folder check: {_start_label(screen)!r}",
        )
        assert "3 files ·" in _painted(host)

        screen.query_one("#library-ingest-start", Button).press()
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second Start press did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1
        assert submitted[0]["source_path"] == str(folder)
        assert toasts == []
```

Run: `$T ui t5-red-ui Tests/UI/test_library_ingest_enter_chip.py`
Expected: `blank` FAILS (`'check this path' is not None`); `keystroke` FAILS at the chip assert (`'check this path' == 'check, then import'`); `imports_only_when...` FAILS ("Enter imported while its chip said 'check this path'"); `folder` FAILS ("the first Enter imported a folder before its file count was on screen"); `armed_start...` FAILS ("the armed Start press imported a folder before its count was shown"). Read each message — a different failure (e.g. a harness error) is not RED.

- [ ] **Step 3: Mark folders in the pre-check**

`tldw_chatbook/Library/ingest_types.py` — after the `skipped_entries` field add:

```python
    #: TASK-34000.33 (L-30a, owner ruling 2026-12-03: folders two-step): the
    #: analysed source is a directory. A press (Enter or Start) armed while
    #: its check ran never imports a folder; it shows the file count.
    source_is_folder: bool = False
```

`tldw_chatbook/Library/ingest_preflight.py`, `analyze_path`: after `path_invalid = False` (:419) add `source_is_folder = False`; first line inside `elif p.is_dir():` add `source_is_folder = True`; in the final `return PreflightResult(...)` add `source_is_folder=source_is_folder,` after `skipped_entries=skipped_entries,`.

- [ ] **Step 4: The one source of the rule** — `tldw_chatbook/Library/library_ingest_state.py`

Directly before `def build_library_ingest_state(` add:

```python
#: TASK-34000.33 (L-30a) -- what Enter does on the Import field, as the
#: footer's Enter chip says it (owner ruling 2026-12-03, folders two-step,
#: amending TASK-34000.20's AC#3 for folders). No verdict yet for the text in
#: the field: a file or URL is checked and then imported by the same press;
#: a folder's press only checks (the owner's copy covers both).
ENTER_CHECK_THEN_IMPORT = "check, then import"
#: The check refused the path or found nothing importable: Enter re-checks,
#: and a file that now passes imports.
ENTER_CHECK_AGAIN_THEN_IMPORT = "check again, then import"
#: The same for a folder, whose re-check only shows the new count.
ENTER_CHECK_FOLDER_AGAIN = "check again"
ENTER_START_IMPORT = "start import"
#: The Start button's label until a folder's verdict says how many files.
START_IMPORT_LABEL = "Start import"


def _files_phrase(count: int) -> str:
    return f"{count} file" + ("" if count == 1 else "s")


def enter_import_files_label(count: int) -> str:
    """The folder Enter chip: ``"import 1 file"`` / ``"import N files"``."""
    return f"import {_files_phrase(count)}"


def start_import_files_label(count: int) -> str:
    """The folder Start label: ``"Import 1 file"`` / ``"Import N files"``."""
    return f"Import {_files_phrase(count)}"


def folder_import_count(
    forecast: IngestForecast | None, preflight: PreflightResult | None
) -> int:
    """How many files a folder import brings in: the forecast's, else the scan's."""
    return int(getattr(forecast, "will_import", 0) or 0) or int(
        getattr(preflight, "total_files", 0) or 0
    )


def ingest_precheck_is_current(form: LibraryIngestFormState) -> bool:
    """True when the stored pre-check describes the text in the field right now.

    (TASK-34000.20 AC#3) The one test a submit, the footer's Enter chip and
    the Start label all use: the controller's
    ``_library_ingest_preflight_is_current`` delegates here (TASK-34000.33).
    """
    return (
        not form.preflight_checking
        and form.preflight is not None
        and form.preflight_path == form.path.strip()
    )


def ingest_verdict_is_path_problem(form: LibraryIngestFormState) -> bool:
    """True when the stored verdict says the PATH itself is wrong.

    (TASK-34000.20 fix round 1, I3) Enter on such a verdict re-checks the
    path; the submit and the footer's Enter chip read this same test.
    """
    return form.preflight is not None and bool(
        getattr(form.preflight, "path_invalid", False)
    )


def ingest_gate_shut_by_the_precheck(state: LibraryIngestCanvasState) -> bool:
    """True when Start is shut on what the pre-check FOUND in the selection.

    (TASK-34000.20, P1-C final fix round I-B) The controller's
    ``_library_ingest_gate_is_shut_by_the_precheck`` delegates here; its
    docstring says why exactly these refusals are the ones a fresh check
    can lift.
    """
    return (
        state.selection_has_nothing_importable is True
        and not state.start_enabled
        and not state.unavailable_line
    )


def ingest_enter_hint(
    *,
    path: str,
    precheck_current: bool,
    rechecks: bool,
    start_enabled: bool,
    source_is_folder: bool,
    import_count: int,
) -> str | None:
    """Return the Enter chip's description, or ``None`` for no Enter chip.

    Args:
        path: The field's text.
        precheck_current: ``ingest_precheck_is_current`` for the form.
        rechecks: Whether Enter re-checks a stored refusal
            (``ingest_verdict_is_path_problem`` or
            ``ingest_gate_shut_by_the_precheck``).
        start_enabled: The Start gate.
        source_is_folder: The verdict is for a folder.
        import_count: ``folder_import_count`` for the verdict.

    Returns:
        What this press does for the field's current text; ``None`` when it
        does nothing an import chip could name (blank field, or a gate shut
        by something a check cannot change -- Enter then repeats the gate
        line's reason). With tooling warnings outstanding the first press
        arms the inline "Press Start again" consent, which is part of
        starting the import, so the chip still reads "start import".
    """
    if not path.strip():
        return None
    if not precheck_current:
        return ENTER_CHECK_THEN_IMPORT
    if rechecks:
        return ENTER_CHECK_FOLDER_AGAIN if source_is_folder else ENTER_CHECK_AGAIN_THEN_IMPORT
    if not start_enabled:
        return None
    if source_is_folder:
        return enter_import_files_label(import_count)
    return ENTER_START_IMPORT
```

(`IngestForecast`, `PreflightResult`, `LibraryIngestFormState` and `LibraryIngestCanvasState` are all defined or imported above that point in this module.)

`LibraryIngestCanvasState`, after `analyze_skipped_running: bool = False`:

```python
    #: TASK-34000.33 (owner ruling 2026-12-03, ruling Q4): the Start
    #: button's label -- "Import N files" once a folder's verdict for the
    #: field's text is in and the gate is open, else "Start import".
    start_label: str = START_IMPORT_LABEL
```

In `build_library_ingest_state`, directly after the `start_enabled = (...)` assignment:

```python
    # TASK-34000.33 (folders two-step): Start names the folder's count once
    # the verdict for the field's text is in; a press before that only checks.
    start_label = (
        start_import_files_label(folder_import_count(forecast, active_preflight))
        if start_enabled
        and ingest_precheck_is_current(form)
        and getattr(active_preflight, "source_is_folder", False)
        else START_IMPORT_LABEL
    )
```

and add `start_label=start_label,` to the returned `LibraryIngestCanvasState(...)`. (Read how `active_preflight` and `forecast` are named at :3202 before pasting; the plan's names match dev 6d60c2b7b1.)

- [ ] **Step 5: Controller, canvas and screen**

Controller imports — in `from ...Library.library_ingest_state import (`, remove `library_ingest_retry_available,` (its only use is replaced below; leaving it would be F401) and add `folder_import_count,`, `ingest_enter_hint,`, `ingest_gate_shut_by_the_precheck,`, `ingest_precheck_is_current,`, `ingest_verdict_is_path_problem,` in alphabetical position.

Replace `_library_ingest_shortcuts_for_current_state` (:976-1009) with:

```python
    def _library_ingest_shortcuts_for_current_state(
        self, state: Any = None
    ) -> tuple[tuple[str, str], ...]:
        """Return prioritized Ingest hints, including Retry only when live.

        TASK-34000.33 (L-30a): the Enter chip names what THIS press does for
        the field's current text, from the SAME predicates a submit obeys
        (``_library_ingest_preflight_is_current``,
        ``_library_ingest_gate_is_shut_by_the_precheck``), and is left out
        when Enter has nothing to do. ``state`` lets a caller that has just
        built the canvas state skip a second build; Retry reads the state's
        ``show_retry_last`` (the same ``library_ingest_retry_available``
        answer) instead of copying the job list on every keystroke.
        """
        shortcuts = list(self.LIBRARY_INGEST_SHORTCUTS)
        if state is None:
            state = self._build_library_ingest_state()
        form = self._library_ingest_form
        enter = ingest_enter_hint(
            path=form.path,
            precheck_current=self._library_ingest_preflight_is_current(),
            rechecks=ingest_verdict_is_path_problem(form)
            or self._library_ingest_gate_is_shut_by_the_precheck(state),
            start_enabled=state.start_enabled,
            source_is_folder=bool(getattr(form.preflight, "source_is_folder", False)),
            import_count=folder_import_count(state.forecast, form.preflight),
        )
        if getattr(self, "_library_ingest_start_consent", None) is not None:
            shortcuts[1] = ("esc", "cancel")
        if state.show_retry_last:
            shortcuts.insert(2, ("r", "retry"))
        if enter is None:
            shortcuts.pop(0)
        else:
            shortcuts[0] = ("enter", enter)
        return tuple(shortcuts)
```

`_resync_library_ingest_footer`: signature `def _resync_library_ingest_footer(self, state: Any = None) -> None:`, add to its docstring "TASK-34000.33: also called on every path keystroke, with the state that keystroke just built.", and change `shortcuts = self._library_ingest_shortcuts_for_current_state()` to `shortcuts = self._library_ingest_shortcuts_for_current_state(state)`.

`_library_ingest_preflight_is_current` — keep its docstring, add the line "TASK-34000.33: the footer's Enter chip and the Start label use the same test (``ingest_precheck_is_current``).", and replace its body with:

```python
        return ingest_precheck_is_current(self._library_ingest_form)
```

`_library_ingest_gate_is_shut_by_the_precheck` — signature `def _library_ingest_gate_is_shut_by_the_precheck(self, state: Any = None) -> bool:`, keep its docstring, add "``state``: a just-built canvas state (the footer's keystroke path passes one); built here when omitted.", and replace its body with:

```python
        return ingest_gate_shut_by_the_precheck(
            state if state is not None else self._build_library_ingest_state()
        )
```

`_submit_library_ingest_form` — replace the three-line `stale_path_problem = (...)` expression with:

```python
        stale_path_problem = not from_armed and ingest_verdict_is_path_problem(form)
```

`handle_library_ingest_path_changed`, replace its last line `self._update_library_ingest_gate(self._build_library_ingest_state())` with:

```python
        state = self._build_library_ingest_state()
        self._update_library_ingest_gate(state)
        # TASK-34000.33 (L-30a): the Enter chip follows every keystroke; it
        # named the previous text's action until the debounced check landed.
        self._resync_library_ingest_footer(state)
```

`_apply_library_ingest_preflight_result`, directly after `fire = armed == generation and self._library_ingest_submit_may_fire()`:

```python
        # Owner ruling 2026-12-03 (TASK-34000.33, folders two-step): a folder
        # is never imported by the press -- Enter or Start -- that checked it;
        # that press shows the file count and the next one imports.
        fire = fire and not getattr(result, "source_is_folder", False)
```

Canvas (`library_ingest_canvas.py` :2055-2061): `Button("Start import", id="library-ingest-start", ...)` → `Button(state.start_label, id="library-ingest-start", ...)` (an attribute, not an interpolation, so the markup census is unaffected).

Screen (`library_screen.py`, `_update_library_ingest_gate`), directly after `start_button.disabled = not new_state.start_enabled` (:19803), exactly one line:

```python
        start_button.label = new_state.start_label  # TASK-34000.33: "Import N files" for a counted folder
```

(Unavoidable: this method is the only place the Start button is refreshed without a recompose; a press on a folder lands here.)

- [ ] **Step 6: Amend the pinned tests**

`Tests/UI/test_library_ingest_keyboard.py` (:266-269) — replace the comment and the `enter check this path` assert with:

```python
        # TASK-34000.33 (L-30a): a blank field has nothing for Enter to do,
        # so no Enter chip is shown.
        assert not any(
            part.startswith("enter ") for part in footer.shortcut_text.split(" | ")
        ), footer.shortcut_text
```

Same file, `test_f1_help_in_ingest_mode_shows_the_same_shared_ingest_set`: replace `assert "enter" in keys` with:

```python
    # TASK-34000.33 (L-30a): this screen's field is blank, so no Enter row.
    assert "enter" not in keys
```

`Tests/UI/test_library_crit10_media_rows.py` — replace `_ingest_enter_label` and `test_the_import_footer_names_what_enter_does_at_each_step` with (a real, unmounted `LibraryScreen`, as the F1 test uses, so the controller's real predicates run — no stub of them):

```python
def _ingest_enter_label(*, path: str, media_db: bool) -> str | None:
    """The Enter hint a real (unmounted) LibraryScreen registers for a CURRENT verdict."""
    from tldw_chatbook.Library.ingest_types import PreflightResult
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
    from Tests.UI.app_factory import _build_test_app

    app = _build_test_app()
    app.library_ingest_jobs = LibraryIngestJobRegistry()
    app.media_db = object() if media_db else None
    screen = LibraryScreen(app)
    form = screen._ingest_state.form
    form.path = path
    if path:
        form.preflight = PreflightResult(
            type_groups={"generic": [path]},
            warnings=[],
            errors=[],
            total_size=10,
            truncated=False,
            total_files=1,
        )
        form.preflight_path = path
    return dict(screen._library_ingest_shortcuts_for_current_state()).get("enter")


def test_the_import_footer_names_what_enter_does_at_each_step():
    """task-32364 AC#3, re-pinned by TASK-34000.33 (L-30a): the chip names
    what THIS press does; the full rule table is in
    ``Tests/Library/test_library_ingest_enter_hint.py``."""
    assert _ingest_enter_label(path="", media_db=True) is None
    assert _ingest_enter_label(path="/x/a.md", media_db=True) == "start import"
    # No media DB: the gate is shut for a reason a check cannot lift.
    assert _ingest_enter_label(path="/x/a.md", media_db=False) is None
```

Same file, `test_the_import_footer_flips_when_the_gate_opens_without_a_recompose`: replace both `assert "enter check this path" in footer_text(), footer_text()` lines with `assert "enter " not in footer_text(), footer_text()` (a blank field: no Enter chip — the footer text has no other "enter " substring), and change the SECOND apply call to pass the path the verdict describes:

```python
        form.path = str(source)
        screen._apply_library_ingest_preflight_result(
            result, screen._ingest_state.preflight_generation, str(source)
        )
```

`Tests/UI/test_library_ingest_tilde_path_and_enter_waits_extended.py`:
- `test_enter_on_a_stale_not_found_verdict_rechecks_the_path` docstring: `the footer says "enter check this path"` → `the footer says "enter check again, then import"`. Behaviour unchanged.
- Replace `test_enter_on_a_current_empty_folder_verdict_rechecks_and_imports_once` with:

```python
async def test_enter_on_a_current_empty_folder_verdict_rechecks_then_imports_on_the_next_press(
    tmp_path, monkeypatch
):
    """P1-C final fix round, I-B, amended by TASK-34000.33 (owner ruling
    2026-12-03, folders two-step): an empty folder that has since gained a
    file re-checks on the first Enter -- which, for a folder, only shows the
    new count -- and the next Enter imports it once. The same seam covers an
    all-unsupported folder, a lone 0-byte file and a selection the targeted
    server takes nothing of (one flag, ``selection_has_nothing_importable``)."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=(160, 45)) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        await _type_path(screen, pilot, str(inbox))
        await _wait_for_precheck(screen, pilot)
        assert screen._ingest_state.form.preflight.total_files == 0
        await _wait_painted_once(host, pilot, "This folder is empty")
        (inbox / "a.md").write_text("# Now there is a file\n", encoding="utf-8")
        before = screen._ingest_state.form.preflight
        await pilot.press("enter")
        await _wait_for_condition(
            pilot,
            lambda: screen._ingest_state.form.preflight is not before
            and screen._ingest_state.form.preflight.total_files == 1,
            timeout=10.0,
            message="Enter did not re-check the folder",
        )
        await pilot.pause(0.3)
        assert submitted == [], "the re-checking press imported a folder (owner ruling)"
        assert "This folder is empty" not in _painted(host)
        await pilot.press("enter")
        await _wait_for_condition(
            pilot, lambda: submitted, timeout=10.0,
            message="the second Enter did not import the folder",
        )
        await pilot.pause(0.3)
        assert len(submitted) == 1, "the second Enter imported more than once"
        assert submitted[0]["source_path"] == str(inbox)
        assert toasts == [], toasts
        # A successful submit clears the path (and with it the stale verdict).
        assert screen._ingest_state.form.path == ""
```

(Leave the module docstring's arms list as it is.)

- [ ] **Step 7: Raise the controller and screen rows**

Measure `wc -l < $WT/tldw_chatbook/UI/Library_Modules/library_ingest_controller.py`. In `Tests/Architecture/test_library_modules_size_ratchet.py`, above the controller row (:309), add:

```python
    # 2026-12-03, TASK-34000.33 L-30a (owner decision: expand limits, don't
    # contort code; owner ruling that day: folders two-step): the Enter chip
    # follows each path keystroke and names what this press does from the
    # submit's own predicates (now delegating to `library_ingest_state`),
    # and a folder's armed press never fires: 3281 -> <measured> (measured).
```

and set the row to the measured value (if the controller shrank, the row still drops to the measurement only when the slack test asks for it: `_SLACK_TOLERANCE_LINES = 50`).

`library_screen.py`: measure `wc -l` (expect 33570) and count methods unchanged; above the row in `Tests/Architecture/test_screen_size_ratchet.py` (:1765) add

```python
    #: 2026-12-03, TASK-34000.33 L-30a (owner decision: expand limits, don't
    #: contort code; owner ruling Q4, folders two-step): the in-place gate
    #: update writes the Start label ("Import N files" for a counted folder):
    #: 33569 -> 33570 lines, methods unchanged (measured).
```

and set `("LibraryScreen", <measured>, 1316)`.

- [ ] **Step 8: Run green**

`$T plain t5 Tests/Library/test_library_ingest_enter_hint.py` → all pass (read: 13 passed).
`$T ui t5-ui Tests/UI/test_library_ingest_enter_chip.py Tests/UI/test_library_ingest_keyboard.py Tests/UI/test_library_crit10_media_rows.py Tests/UI/test_library_ingest_tilde_path_and_enter_waits.py Tests/UI/test_library_ingest_tilde_path_and_enter_waits_extended.py Tests/UI/test_library_ingest_retry_last.py Tests/UI/test_library_ingest_canvas.py Tests/UI/test_library_ingest_queue_journeys.py` → all pass (whole files: the light tier runs every edited one; a red shared with dev is still reported).
`$T nu t5-arch Tests/Architecture/test_library_ingest_wiring.py Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Library/test_library_ingest_state.py` → pass.
`cd $WT && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_markup_interpolation.py` → OK.
ADR-097 run → passes; record the line.
**Mutation checks (one-line guards):** delete the `self._resync_library_ingest_footer(state)` line → `test_the_enter_chip_follows_each_keystroke...` must FAIL; delete `fire = fire and not ...source_is_folder...` → both folder Pilots must FAIL; delete the `start_button.label = ...` line in the screen → `test_an_armed_start_press_on_a_folder...` must FAIL on the label wait. Restore each with Edit (never `git checkout`) and re-run the Pilot file green.

- [ ] **Step 9: User Guide** (`Docs/User_Guide/library/import-and-export.md`)

Pre-check bullet (:67-75): replace the text from "Enter (and Start import) start an import only once…" up to "…imports if it now passes." with:

```markdown
  The footer's Enter hint always says what Enter will do for what is in
  the field, and an empty field shows none. Before the pre-check has a
  verdict it reads "enter check, then import": for a file or URL, Enter
  (or Start import) waits for the check and imports when it lands —
  never when the check says the path is wrong. For a folder that press
  only checks: the summary shows how many files the folder holds, the
  hint becomes "enter import N files", the button reads "Import N
  files", and the next press imports them (with the folder's summary
  already on screen, one press imports). When the check has refused what
  is in the field — it could not find the path, or the folder is empty or
  holds nothing it can import — the hint reads "enter check again, then
  import" ("enter check again" for a folder): Enter re-runs the check, so
  a file you have just created or added to the folder is picked up.
```

Keep the following sentences ("Leaving the Import canvas, … nothing imports until you press again.") unchanged.

"Start import" table row (:294): insert after `| "Start import" | Queues everything the pre-check found.` the sentence ` For a folder, a press made before its pre-check has finished only checks: the summary shows the file count, the button then reads "Import N files", and the next press imports.`

Keyboard paragraph (:453-468): replace "**Enter** in the path field takes two different actions depending on where you are, and the footer names the one it will take: on a path that has not been checked yet it runs the pre-check and the footer reads **`enter check this path`**; once the gate line clears the footer reads **`enter start import`** and Enter starts the import." with:

```markdown
**Enter** in the path field does what the footer's Enter hint says, and
the hint follows every keystroke: **`enter check, then import`** before
the pre-check has a verdict (for a folder, that press only checks and
shows its file count); **`enter start import`** — **`enter import N
files`** for a folder — once the gate line clears; **`enter check again,
then import`** (**`enter check again`** for a folder) when the check
refused the path. An empty field shows no Enter hint.
```

and, in the same paragraph's last sentence, replace "`enter check this path` / `enter start import`, `esc back`, and, when available, `r retry`." with "the current Enter hint, `esc back`, and, when available, `r retry`." Then `grep -n "check this path" Docs/User_Guide/library/import-and-export.md` → no output.

- [ ] **Step 10: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Library/ingest_types.py tldw_chatbook/Library/ingest_preflight.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Screens/library_screen.py Tests/Library/test_library_ingest_enter_hint.py Tests/UI/test_library_ingest_enter_chip.py Tests/UI/test_library_ingest_keyboard.py Tests/UI/test_library_crit10_media_rows.py Tests/UI/test_library_ingest_tilde_path_and_enter_waits_extended.py --select F` → clean.

```bash
cd $WT && git add tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Library/ingest_types.py tldw_chatbook/Library/ingest_preflight.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Screens/library_screen.py Tests/Library/test_library_ingest_enter_hint.py Tests/UI/test_library_ingest_enter_chip.py Tests/UI/test_library_ingest_keyboard.py Tests/UI/test_library_crit10_media_rows.py Tests/UI/test_library_ingest_tilde_path_and_enter_waits_extended.py Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Docs/User_Guide/library/import-and-export.md
git commit -m "fix(library): the Import Enter chip and Start label say what the press does (TASK-34000.33 L-30a)

The footer read 'enter check this path' while an armed Enter imported a
60-file folder: the chip was refreshed only when the debounced check
landed. It now follows every keystroke and is derived from the submit's
own predicates; per the owner rulings of 2026-12-03 a folder's armed
press (Enter or Start) only shows its file count, Start then reads
'Import N files', and the next press imports.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 6: L-30b — "Cancel remaining (N)" on a running local batch, counted in the receipt

**Files:**
- Modify: `tldw_chatbook/Library/library_ingest_jobs.py` (imports; module helpers after `count_duplicate_done_jobs`; `cancel_queued_batch` before `def mark_skipped(`)
- Modify: `tldw_chatbook/Library/library_ingest_state.py` (imports :42-47; prefix + regex + `IngestQueueGroup` :2655-2668; `_flush` :2783-2790)
- Modify: `tldw_chatbook/Widgets/Library/library_ingest_canvas.py` (imports :46-56; compose :592-620; new `_compose_batch_header`; `_compose_queue_row` :732-758)
- Modify: `tldw_chatbook/UI/Library_Modules/library_ingest_controller.py` (imports :469-481; `handle_library_ingest_cancel` :2737; new `_cancel_library_ingest_batch_remaining`; receipt :1236-1385)
- Modify: `tldw_chatbook/UI/Library_Modules/library_ingest_state.py:167` (5-tuple baseline)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (controller row)
- Create: `Tests/Library/test_library_ingest_cancel_remaining.py`
- Create: `Tests/UI/test_library_ingest_batch_cancel.py`
- Modify: `Docs/User_Guide/library/import-and-export.md` (Queue bullet)

**Interfaces:**
- Consumes (Task 5): nothing it calls — only the controller and `library_ingest_state.py` as Task 5 left them (the controller ratchet row Task 5 set is this task's starting value; Task 5's `start_label` field sits beside this task's `IngestQueueGroup` changes in the same module).
- Produces: `library_ingest_jobs.INGEST_BATCH_CANCELLED_REASON = "Cancelled before it started."`, `is_cancellable_queued_member(job: LibraryIngestJob, batch_id: str | None) -> bool`, `LibraryIngestJobRegistry.cancel_queued_batch(batch_id: str, *, reason: str = INGEST_BATCH_CANCELLED_REASON) -> int`; `library_ingest_state.INGEST_CANCEL_BATCH_ID_PREFIX = "library-ingest-cancel-batch-"`, `IngestQueueGroup.cancel_remaining: int = 0`, `IngestQueueGroup.cancel_label -> str`; canvas `LibraryIngestQueuePanel._compose_batch_header(group: IngestQueueGroup)`; the settle receipt appends `"N cancelled"`.

- [ ] **Step 1: Write the failing unit tests** — `Tests/Library/test_library_ingest_cancel_remaining.py`:

```python
"""TASK-34000.33 (L-30b): "Cancel remaining (N)" stops a local batch's waiting files.

The review's 60-file import ("bulk60 — 60 files · active · 3 parsing · 1
writing · 54 queued · 2 done") offered no way to stop it. Files that have not
started are cancelled; running ones finish and are kept, finished ones keep
their outcome, and other owners' jobs are never touched.
"""

from __future__ import annotations

import pytest

from tldw_chatbook.Library.library_ingest_jobs import (
    INGEST_BATCH_CANCELLED_REASON,
    IngestJobState,
    LibraryIngestJob,
    LibraryIngestJobRegistry,
)
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
)

QUEUED = IngestJobState.QUEUED
PARSING = IngestJobState.PARSING
WRITING = IngestJobState.WRITING
DONE = IngestJobState.DONE
CANCELLED = IngestJobState.CANCELLED
BATCH = "local-0123456789ab"


def _job(n: int, state: IngestJobState, **fields) -> LibraryIngestJob:
    defaults = dict(
        job_id=f"ingest-job-{n}",
        source_path=f"/data/inbox/file-{n:02d}.md",
        state=state,
        batch_id=BATCH,
        submitted_at=100.0 + n,
        media_id=n if state is DONE else None,
    )
    defaults.update(fields)
    return LibraryIngestJob(**defaults)


def _registry(jobs) -> tuple[LibraryIngestJobRegistry, list[int]]:
    registry = LibraryIngestJobRegistry()
    registry.restore(list(jobs), next_id=len(jobs) + 1)
    notified: list[int] = []
    registry.add_listener(lambda: notified.append(1))
    return registry, notified


def test_cancel_queued_batch_cancels_only_the_batch_files_that_have_not_started():
    registry, notified = _registry(
        [
            _job(1, DONE),
            _job(2, DONE),
            _job(3, PARSING),
            _job(4, WRITING),
            _job(5, QUEUED),
            _job(6, QUEUED),
            _job(7, QUEUED),
            _job(8, QUEUED, batch_id="local-otherbatch01"),
            _job(9, QUEUED, batch_id=None),
        ]
    )

    assert registry.cancel_queued_batch(BATCH) == 3

    states = {job.job_id: job.state for job in registry.jobs()}
    assert states == {
        "ingest-job-1": DONE,
        "ingest-job-2": DONE,
        "ingest-job-3": PARSING,
        "ingest-job-4": WRITING,
        "ingest-job-5": CANCELLED,
        "ingest-job-6": CANCELLED,
        "ingest-job-7": CANCELLED,
        "ingest-job-8": QUEUED,
        "ingest-job-9": QUEUED,
    }
    cancelled = [registry.get_job(f"ingest-job-{n}") for n in (5, 6, 7)]
    assert {job.error for job in cancelled} == {INGEST_BATCH_CANCELLED_REASON}
    assert all(job.finished_at_wall for job in cancelled)
    assert notified == [1], "one listener notification for the whole batch"
    # The dispatcher passes them by: they are never parsed.
    assert registry.next_queued().job_id == "ingest-job-8"
    assert registry.mark_parsing("ingest-job-5") is None


def test_cancel_queued_batch_leaves_other_owners_jobs_alone():
    registry, notified = _registry(
        [
            _job(1, QUEUED, dispatch_held=True),
            _job(2, QUEUED, research_source_operation_id="op-0001"),
            _job(3, QUEUED, origin="server"),
        ]
    )

    assert registry.cancel_queued_batch(BATCH) == 0
    assert notified == []
    assert registry.counts()["cancelled"] == 0


def test_an_active_local_batch_header_offers_cancel_remaining_for_its_waiting_files():
    states = [QUEUED] * 54 + [PARSING] * 3 + [WRITING] + [DONE] * 2
    jobs = tuple(_job(n, state) for n, state in enumerate(states, start=1))

    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups

    assert group.cancel_remaining == 54
    assert group.cancel_label == "Cancel remaining (54)"


@pytest.mark.parametrize(
    "fields",
    [
        dict(origin="server"),
        dict(dispatch_held=True),
        dict(research_source_operation_id="op-0001"),
        dict(batch_id="local batch/with spaces"),
    ],
    ids=["server", "held", "research", "not-id-safe"],
)
def test_no_cancel_offer_for_batches_it_must_not_touch(fields):
    """Review Focus 4."""
    jobs = tuple(_job(n, QUEUED, **fields) for n in (1, 2))
    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups
    assert group.cancel_remaining == 0


def test_a_batch_with_nothing_waiting_offers_no_cancel():
    jobs = (_job(1, DONE), _job(2, CANCELLED), _job(3, PARSING))
    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups
    assert group.cancel_remaining == 0
```

Run: `$T plain t6-red Tests/Library/test_library_ingest_cancel_remaining.py` → collection ERROR `ImportError: cannot import name 'INGEST_BATCH_CANCELLED_REASON'` (stated reason: the registry has no batch cancel). Read it.

- [ ] **Step 2: Write the failing Pilot tests** — `Tests/UI/test_library_ingest_batch_cancel.py`:

```python
"""TASK-34000.33 (L-30b): a running local batch can be stopped from its queue header.

Files not yet started are cancelled, running and finished ones are kept, and
the settle receipt counts both ("Import finished — 3 imported · 3 cancelled").
"""

from __future__ import annotations

import pytest
from textual.widgets import Button, Static

from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import _import_canvas
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState, LibraryIngestJob
from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
BATCH = "local-0123456789ab"
BUTTON = f"#library-ingest-cancel-batch-{BATCH}"


def _job(n, state, **fields):
    defaults = dict(
        job_id=f"ingest-job-{n}",
        source_path=f"/data/bulk60/bulk-{n:02d}.md",
        state=state,
        batch_id=BATCH,
        submitted_at=100.0 + n,
        media_id=n if state is IngestJobState.DONE else None,
    )
    defaults.update(fields)
    return LibraryIngestJob(**defaults)


def _bulk60_waiting_first():
    states = [IngestJobState.QUEUED] * 54 + [IngestJobState.PARSING] * 3
    states += [IngestJobState.WRITING] + [IngestJobState.DONE] * 2
    return tuple(_job(n, state) for n, state in enumerate(states, start=1))


def _collapsed_failures_first():
    failed = [_job(n, IngestJobState.FAILED, error="Bad codec") for n in (1, 2)]
    return tuple(failed + [_job(n, IngestJobState.QUEUED) for n in (3, 4, 5)])


@pytest.mark.parametrize(
    ("jobs", "remaining"),
    [(_bulk60_waiting_first(), 54), (_collapsed_failures_first(), 3)],
    ids=["header-on-a-row", "header-on-a-collapsed-group"],
)
async def test_a_running_local_batch_header_renders_cancel_remaining(jobs, remaining):
    """RED on dev: no such button. Both header paths (a lone row, a collapsed
    outcome group's leader) carry it right under the header line."""
    state = build_library_ingest_state(jobs, form=_default_form())
    async with _CanvasHost(state).run_test(size=SIZE) as pilot:
        button = pilot.app.query_one(BUTTON, Button)
        assert str(button.label) == f"Cancel remaining ({remaining})"
        header = pilot.app.query(".library-ingest-batch-header").first(Static)
        siblings = list(header.parent.children)
        assert siblings.index(button) == siblings.index(header) + 1


async def _seeded_screen(tmp_path, monkeypatch):
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    return app, host, toasts


def _seed(registry, *, running: bool) -> list[str]:
    """Submit six files AFTER mount (the screen sees the 0 -> N crossing, as
    in a real run), finish two, start one when ``running``."""
    ids = [
        registry.submit(source_path=f"/data/inbox/file-{n}.md", batch_id=BATCH).job_id
        for n in range(6)
    ]
    for job_id in ids[:2]:
        registry.mark_parsing(job_id)
        registry.mark_writing(job_id)
        registry.mark_done(job_id, media_id=1)
    if running:
        registry.mark_parsing(ids[2])
    return ids


def _receipts(toasts: list[str]) -> list[str]:
    return [toast for toast in toasts if toast.startswith("Import finished")]


async def test_cancel_remaining_keeps_finished_and_running_files_and_the_receipt_counts_both(
    tmp_path, monkeypatch
):
    """AC#5. RED on dev: no Cancel remaining button."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        ids = _seed(registry, running=True)

        button = await _wait_for_selector(screen, pilot, BUTTON)
        assert str(button.label) == "Cancel remaining (3)"
        button.press()
        await _wait_for_condition(
            pilot, lambda: registry.counts()["cancelled"] == 3, timeout=10.0,
            message="the waiting files were not cancelled",
        )

        states = [registry.get_job(job_id).state for job_id in ids]
        assert states == [IngestJobState.DONE] * 2 + [IngestJobState.PARSING] + [
            IngestJobState.CANCELLED
        ] * 3
        await _wait_for_condition(
            pilot, lambda: not screen.query(BUTTON), timeout=10.0,
            message="Cancel remaining stayed after nothing was left to cancel",
        )
        headers = [str(w.content) for w in screen.query(".library-ingest-batch-header")]
        assert any("3 cancelled" in h and "2 done" in h and "1 parsing" in h for h in headers), headers
        assert _receipts(toasts) == [], "the receipt fired while a file was still running"

        # The running file finishes and is kept; then the batch settles.
        registry.mark_writing(ids[2])
        registry.mark_done(ids[2], media_id=3)
        await _wait_for_condition(
            pilot, lambda: _receipts(toasts), timeout=10.0, message="no settle receipt",
        )
        assert _receipts(toasts) == ["Import finished — 3 imported · 3 cancelled"]


async def test_cancel_with_nothing_running_settles_at_once(tmp_path, monkeypatch):
    """Review Focus 4: every remaining file was waiting, so the cancel itself settles."""
    app, host, toasts = await _seeded_screen(tmp_path, monkeypatch)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        _seed(registry, running=False)

        button = await _wait_for_selector(screen, pilot, BUTTON)
        assert str(button.label) == "Cancel remaining (4)"
        button.press()
        await _wait_for_condition(
            pilot, lambda: _receipts(toasts), timeout=10.0, message="no settle receipt",
        )
        assert _receipts(toasts) == ["Import finished — 2 imported · 4 cancelled"]
```

Run: `$T ui t6-red-ui Tests/UI/test_library_ingest_batch_cancel.py` → every test FAILS on the missing button (`NoMatches` for `#library-ingest-cancel-batch-...`, or `_wait_for_selector`'s timeout naming it). Read them.

- [ ] **Step 3: Registry** (`library_ingest_jobs.py`)

Add `from tldw_chatbook.Utils.timestamps import utc_now_iso` after the `from tldw_chatbook.STT.persistence import (...)` block. After the `count_duplicate_done_jobs` function (before `class LibraryIngestJobRegistry`) add:

```python
#: TASK-34000.33 (L-30b): what a batch-cancelled job's row says about it.
INGEST_BATCH_CANCELLED_REASON = "Cancelled before it started."


def is_cancellable_queued_member(job: LibraryIngestJob, batch_id: str | None) -> bool:
    """True for a job "Cancel remaining" may stop: queued, local, in ``batch_id``.

    Running jobs finish (nothing is left half-written), finished ones keep
    their outcome, and held Research operations and server jobs belong to
    their own owners.
    """
    return (
        batch_id is not None
        and job.batch_id == batch_id
        and job.state is IngestJobState.QUEUED
        and job.origin == "local"
        and not job.superseded
        and not job.dismissed
        and not job.dispatch_held
        and not job.research_source_operation_id
    )
```

Directly before `    def mark_skipped(` add:

```python
    def cancel_queued_batch(
        self, batch_id: str, *, reason: str = INGEST_BATCH_CANCELLED_REASON
    ) -> int:
        """Cancel the files of a local batch that have not started.

        TASK-34000.33 (L-30b): "Cancel remaining (N)" on a batch header.
        Only ``is_cancellable_queued_member`` jobs change; ``next_queued`` and
        ``mark_parsing`` then pass them by. One listener notification for the
        whole batch. UI-thread only, like every mutator.

        Args:
            batch_id: The batch whose waiting files to cancel.
            reason: Stored in each cancelled job's ``error`` (its row shows it).

        Returns:
            How many jobs were cancelled; ``0`` changes and notifies nothing.
        """
        finished_at = time.monotonic()
        finished_at_wall = utc_now_iso()
        cancelled = 0
        for index, current in enumerate(self._jobs):
            if not is_cancellable_queued_member(current, batch_id):
                continue
            updated = replace(
                current,
                state=IngestJobState.CANCELLED,
                error=reason,
                finished_at=finished_at,
                finished_at_wall=finished_at_wall,
            )
            self._jobs[index] = updated
            self._persist(updated)
            cancelled += 1
        if cancelled:
            self._notify_listeners()
        return cancelled
```

- [ ] **Step 4: State** (`Library/library_ingest_state.py`)

Add `is_cancellable_queued_member,` to the `from tldw_chatbook.Library.library_ingest_jobs import (` list. Directly above `@dataclass(frozen=True)\nclass IngestQueueGroup:` add:

```python
#: TASK-34000.33 (L-30b): id prefix of a local batch header's "Cancel
#: remaining (N)" button; the rest of the id is the batch id.
INGEST_CANCEL_BATCH_ID_PREFIX = "library-ingest-cancel-batch-"
#: Only a batch id that is already a valid widget-id fragment gets the
#: button (local folder imports use ``local-<hex>``); any other gets none
#: rather than an id Textual would reject.
_ID_SAFE_BATCH = re.compile(r"[A-Za-z0-9_-]+")
```

In `IngestQueueGroup`, add to the Attributes docstring `cancel_remaining: Files of a LOCAL batch that have not started (TASK-34000.33); 0 for singletons, server and Research batches, and a batch with nothing waiting.` and after `job_ids: tuple[str, ...]`:

```python
    cancel_remaining: int = 0

    @property
    def cancel_label(self) -> str:
        """The header action's label, e.g. ``"Cancel remaining (54)"``."""
        return f"Cancel remaining ({self.cancel_remaining})"
```

In `build_ingest_queue_groups._flush`, replace the headed-group `groups.append(IngestQueueGroup(...))` with:

```python
        cancel_remaining = (
            sum(1 for job in members if is_cancellable_queued_member(job, run_batch))
            if _ID_SAFE_BATCH.fullmatch(run_batch)
            else 0
        )
        groups.append(
            IngestQueueGroup(
                batch_id=run_batch,
                header_line=header,
                job_ids=tuple(job.job_id for job in members),
                cancel_remaining=cancel_remaining,
            )
        )
```

- [ ] **Step 5: Canvas** (`library_ingest_canvas.py`)

Add `INGEST_CANCEL_BATCH_ID_PREFIX,` and `IngestQueueGroup,` to the `from tldw_chatbook.Library.library_ingest_state import (` list. In `LibraryIngestQueuePanel.compose`:

```python
        headers_before: dict[str, IngestQueueGroup] = {}
        for group in state.queue_groups:
            if group.header_line and group.job_ids:
                headers_before[group.job_ids[0]] = group
```

and replace the leader-path header block with:

```python
            member_headers = dict(headers_before)
            header_group = member_headers.pop(leader.job_id, None)
            if header_group is not None:
                yield from self._compose_batch_header(header_group)
```

In `_compose_queue_row`: annotation `headers_before: dict[str, IngestQueueGroup],`; docstring arg `headers_before: Batch header group keyed by its run's first job id.`; replace its header block with:

```python
        header_group = headers_before.get(row.job_id)
        if header_group is not None:
            yield from self._compose_batch_header(header_group)
```

Add directly above `def _compose_queue_row(`:

```python
    def _compose_batch_header(self, group: IngestQueueGroup) -> ComposeResult:
        """A batch's header line, then -- while a local batch still has files
        waiting -- its "Cancel remaining (N)" action (TASK-34000.33, L-30b).

        Reuses the row Cancel's classes, so the screen's existing
        ``.library-ingest-cancel`` relay delivers it to the controller.
        """
        yield Static(
            group.header_line,
            classes="library-ingest-batch-header",
            markup=False,
        )
        if group.cancel_remaining and group.batch_id:
            yield Button(
                group.cancel_label,
                id=f"{INGEST_CANCEL_BATCH_ID_PREFIX}{group.batch_id}",
                classes=(
                    "library-canvas-action library-ingest-cancel "
                    "library-ingest-row-action"
                ),
                compact=True,
                tooltip=(
                    "Stops the files that have not started. Files already "
                    "importing finish and are kept."
                ),
            )
```

- [ ] **Step 6: Controller** (`library_ingest_controller.py`)

Add `INGEST_CANCEL_BATCH_ID_PREFIX,` to the `from ...Library.library_ingest_state import (` list. In `handle_library_ingest_cancel`, directly after `event.stop()`:

```python
        button_id = event.button.id or ""
        if button_id.startswith(INGEST_CANCEL_BATCH_ID_PREFIX):
            # TASK-34000.33 (L-30b): a local batch header's "Cancel remaining".
            self._cancel_library_ingest_batch_remaining(
                button_id[len(INGEST_CANCEL_BATCH_ID_PREFIX):]
            )
            return
```

Add after `handle_library_ingest_cancel`:

```python
    def _cancel_library_ingest_batch_remaining(self, batch_id: str) -> None:
        """Cancel a local batch's files that have not started; keep the rest.

        Files already parsing or writing finish and are kept, so nothing is
        left half-written; the registry listener repaints the queue, and the
        settle receipt counts what was cancelled.
        """
        cancel = getattr(self._library_ingest_registry(), "cancel_queued_batch", None)
        if callable(cancel):
            cancel(batch_id)
```

Receipt — in `_handle_library_ingest_registry_changed`: after `skipped_now = counts.get("skipped", 0)` add `cancelled_now = counts.get("cancelled", 0)`; make the baseline a 5-tuple everywhere in that method:

```python
        (
            baseline_done,
            baseline_failed,
            baseline_matched,
            baseline_skipped,
            baseline_cancelled,
        ) = self._library_ingest_batch_baseline
        if (
            done_now < baseline_done
            or failed_now < baseline_failed
            or matched_now < baseline_matched
            or skipped_now < baseline_skipped
            or cancelled_now < baseline_cancelled
        ):
            ...  # (keep the existing comment)
            baseline_done = min(baseline_done, done_now)
            baseline_failed = min(baseline_failed, failed_now)
            baseline_matched = min(baseline_matched, matched_now)
            baseline_skipped = min(baseline_skipped, skipped_now)
            baseline_cancelled = min(baseline_cancelled, cancelled_now)
            self._library_ingest_batch_baseline = (
                baseline_done,
                baseline_failed,
                baseline_matched,
                baseline_skipped,
                baseline_cancelled,
            )
```

and the 0 → N capture tuple gains `cancelled_now,` as its fifth element. In `_report_library_ingest_batch_settle`: destructure the same five names; after `skipped = max(0, counts.get("skipped", 0) - baseline_skipped)` add `cancelled = max(0, counts.get("cancelled", 0) - baseline_cancelled)`; after the `if skipped > 0:` append add:

```python
        if cancelled > 0:
            # TASK-34000.33 (L-30b): the receipt says what stopped as well
            # as what landed.
            parts.append(f"{cancelled} cancelled")
```

(The severity expression is unchanged: a cancel with no failures is "information".)

`tldw_chatbook/UI/Library_Modules/library_ingest_state.py:162-167`: the comment's "(done, failed)" → "(done, failed, matched, skipped, cancelled)" and

```python
    batch_baseline: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)
```

- [ ] **Step 7: Raise the controller row** — measure, then add above the row:

```python
    # 2026-12-03, TASK-34000.33 L-30b (same owner decision): a local batch's
    # header "Cancel remaining (N)" is routed to the registry
    # (`_cancel_library_ingest_batch_remaining`) and the settle receipt
    # counts cancelled files: <T5 value> -> <measured> (measured).
```

- [ ] **Step 8: Run green**

`$T plain t6 Tests/Library/test_library_ingest_cancel_remaining.py` → 8 passed.
`$T ui t6-ui Tests/UI/test_library_ingest_batch_cancel.py` → 4 passed.
`$T nu t6-lib Tests/Library/test_library_ingest_state.py Tests/Library/test_library_ingest_jobs.py` → pass.
`$T ui t6-ui2 Tests/UI/test_library_ingest_canvas.py Tests/UI/test_library_ingest_queue_journeys.py Tests/UI/test_library_screen.py Tests/UI/test_library_ingest_enter_chip.py` → pass; any red is checked against the dev worktree and reported if shared.
`$T nu t6-arch Tests/Architecture/test_library_ingest_wiring.py Tests/Architecture/test_library_modules_size_ratchet.py` → pass.
ADR-097 run → passes; record the line.
`cd $WT && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_timestamp_writers.py && /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python scripts/check_markup_interpolation.py` → both OK.
**Mutation check:** in `is_cancellable_queued_member` delete `and job.state is IngestJobState.QUEUED` → `test_cancel_queued_batch_cancels_only_the_batch_files_that_have_not_started` must FAIL; restore with Edit.

**Known risks to report (from `preflight-2a.md`):** (a) the new header button is a focus stop on every id-safe local batch with waiting files, so a Tab-order test can move — the run above covers the queue journeys; Task 8's paired `test_library_shell.py` run covers the rest; (b) a cancelled job's `finished_at_wall` is canonical `…Z` (ADR-173) beside older `+00:00` stamps, and the batch header's age takes `max()` of them as strings (`library_ingest_state.py:2772`): ordering is only wrong between two stamps in the same second (low; recorded, not fixed here).

- [ ] **Step 9: User Guide** — in the Queue bullet, after the sentence ending `rather than adding a contradictory `running` synonym.`, add:

```markdown
  While a folder import on this machine still has files waiting, its header
  carries **"Cancel remaining (N)"**: it stops the N files that have not
  started (their rows read "⊘ cancelled"); files already importing finish
  and are kept, and finished ones stay as they are.
```

and change the settle example to: `("Import finished — 3 imported · 1 failed", or "… · 54 cancelled" after a Cancel remaining)`.

- [ ] **Step 10: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/Library/library_ingest_jobs.py tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/UI/Library_Modules/library_ingest_state.py Tests/Library/test_library_ingest_cancel_remaining.py Tests/UI/test_library_ingest_batch_cancel.py --select F` → clean.

```bash
cd $WT && git add tldw_chatbook/Library/library_ingest_jobs.py tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/UI/Library_Modules/library_ingest_state.py Tests/Library/test_library_ingest_cancel_remaining.py Tests/UI/test_library_ingest_batch_cancel.py Tests/Architecture/test_library_modules_size_ratchet.py Docs/User_Guide/library/import-and-export.md
git commit -m "feat(library): Cancel remaining on a running folder import (TASK-34000.33 L-30b)

A mistaken 60-file import could not be stopped. A local batch's queue
header now offers 'Cancel remaining (N)': files that have not started are
cancelled, running and finished ones are kept, and the settle receipt
counts both.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 7: L-33c — the first import says it is downloading a model, and from where, before it does

**Ruling Q1 (pre-flight, 2026-12-03):** on a fresh profile the model is downloaded INSIDE `_get_service()` — `get_shared_rag_service()` → `create_rag_service()` → `RAGService.__init__` (`rag_service.py:785` builds the wrapper, `:858` calls `_get_embedding_dimension()`) → `create_embedding("test")` (`embeddings_wrapper.py:950`). A probe after the build would find the model cached and say nothing. So the disclosure is decided from the RAG config the build will use (model name + model cache dir) BEFORE `_get_service()`, and the tests run the indexer through the real shared-build path, replacing only the construction seam (`create_rag_service`, where the model loader runs) and the config it builds from.

**Files:**
- Create: `tldw_chatbook/RAG_Search/model_download_disclosure.py`
- Modify: `tldw_chatbook/RAG_Search/simplified/embeddings_wrapper.py` (module functions `is_mock_embedding_model` + `hub_repo_for_model` after `_BARE_HF_MODEL_ID_ALIASES` (:148-150); `__init__`'s mock test (:203-207) calls the first)
- Modify: `tldw_chatbook/RAG_Search/ingestion_indexing.py` (`IngestionIndexer.__init__` :1132; setter beside :1239; `_process_batch` :1351-1358 + new `_index_batch_with`; `_announce_model_download`/`_notify_preparation` after `_notify_guidance`; `install_media_ingest_hook` :1704-1741)
- Modify: `tldw_chatbook/Library/library_ingest_jobs.py` (registry field/property/setter + `notifying_preparation_only`; module function `index_preparation_notifier`)
- Modify: `tldw_chatbook/Library/library_ingest_state.py` (`LibraryIngestCanvasState.index_preparation_line`; `build_library_ingest_state` param)
- Modify: `tldw_chatbook/Widgets/Library/library_ingest_canvas.py` (queue panel line)
- Modify: `tldw_chatbook/UI/Library_Modules/library_ingest_controller.py` (`_handle_library_ingest_registry_changed` :1224-1226: a preparation-only change does not disarm "Clear finished")
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (+1 line in `_build_library_ingest_state`'s `build_library_ingest_state(...)` call, ~:20129)
- Modify: `tldw_chatbook/app.py` (+2 lines at :2196-2201 — one line lower after Task 2)
- Modify: `Tests/Architecture/test_module_size_ratchet.py` (app.py row), `Tests/Architecture/test_screen_size_ratchet.py` (library_screen row :1765), `Tests/Architecture/test_library_modules_size_ratchet.py` (controller row)
- Create: `Tests/RAG/test_model_download_disclosure.py`, `Tests/Library/test_library_index_preparation.py`, `Tests/UI/test_library_ingest_index_preparation.py`
- Modify: `Docs/User_Guide/library/import-and-export.md` (Queue bullet)

**Interfaces:**
- Consumes: Tasks 1–2 for the clean live screen (Task 8); `LibraryIngestJobRegistry` listeners as in Task 6.
- Produces: `model_download_disclosure.HUGGING_FACE = "Hugging Face"`, `ModelDownloadDisclosure(repo_id: str, source: str)` with `.line -> str` (`"Preparing search index — one-time model download: <repo_id> from <source>…"`), `pending_model_download(config: Any = None) -> ModelDownloadDisclosure | None` (resolves the active RAG config when `None`), seams `_hub_offline() -> bool`, `_model_cached(repo_id: str, cache_dir: str | None) -> bool`, `_model_cache_dir() -> str`, `_hub_source() -> str`; `embeddings_wrapper.is_mock_embedding_model(model_name: str) -> bool`, `embeddings_wrapper.hub_repo_for_model(model_name: str) -> str | None`; `IngestionIndexer.set_preparation_notifier(notifier: Callable[[str | None], None] | None)`; `install_media_ingest_hook(..., preparation_notifier=None)`; `LibraryIngestJobRegistry.set_index_preparation(line: str | None) -> None`, `.index_preparation -> str`, `.notifying_preparation_only -> bool`; `library_ingest_jobs.index_preparation_notifier(app: Any) -> Callable[[str | None], None]`; `build_library_ingest_state(..., index_preparation_line: str = "")`; `LibraryIngestCanvasState.index_preparation_line: str = ""`; queue widget id `library-ingest-index-preparation`.

- [ ] **Step 1: Write the failing RAG tests** — `Tests/RAG/test_model_download_disclosure.py`:

```python
"""TASK-34000.33 (L-33c): a first import that downloads the embedding model says so, first.

The review's fresh profile spent ~15.7 s fetching a model from Hugging Face
with nothing on screen but a log warning painted over the tab bar. That
download happens while the shared RAG service is BUILT (``RAGService.__init__``
-> ``_get_embedding_dimension()`` -> a probe embed), so the line is decided
from the RAG config before the build. The indexer tests run through the real
``get_shared_rag_service`` path (``rag_service=None``) and replace only its
construction seam, ``create_rag_service`` -- where the model loader runs --
and the config it builds from: the two seams ``TestSharedRagServiceLockDeadlock``
already patches. The hub probes ``_hub_offline``/``_model_cached`` are patched
as well (TASK-21562: the suite runs offline, frozen at import), so nothing
reaches the network.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from Tests.RAG.test_ingestion_indexing import FakeRAGService, _entry
from tldw_chatbook.DB.RAG_Indexing_DB import RAGIndexingDB
from tldw_chatbook.RAG_Search import ingestion_indexing
from tldw_chatbook.RAG_Search import model_download_disclosure as disclosure
from tldw_chatbook.RAG_Search.ingestion_indexing import (
    IngestionIndexer,
    get_ingestion_indexer,
    install_media_ingest_hook,
    reset_ingestion_indexer,
    uninstall_media_ingest_hook,
)

REPO = "sentence-transformers/all-MiniLM-L6-v2"
LINE = f"Preparing search index — one-time model download: {REPO} from Hugging Face…"


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Online hub, empty cache, default endpoint -- the review's fresh profile."""
    state = SimpleNamespace(offline=False, cached=set())
    monkeypatch.setattr(disclosure, "_hub_offline", lambda: state.offline)
    monkeypatch.setattr(
        disclosure, "_model_cached", lambda repo, cache_dir: repo in state.cached
    )
    monkeypatch.setattr(disclosure, "_model_cache_dir", lambda: str(tmp_path / "models"))
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return state


@pytest.fixture
def rag_config(monkeypatch):
    """The config the shared build resolves: ``all-MiniLM-L6-v2``, as on a fresh profile."""
    import tldw_chatbook.RAG_Search.simplified.active_config as active_config

    config = SimpleNamespace(embedding_model="all-MiniLM-L6-v2")
    monkeypatch.setattr(
        active_config, "resolve_active_rag_config", lambda *args, **kwargs: config
    )
    return config


def test_an_uncached_hub_model_is_disclosed_with_its_repo_and_source(hub, rag_config):
    found = disclosure.pending_model_download()
    assert found is not None
    assert (found.repo_id, found.source) == (REPO, "Hugging Face")
    assert found.line == LINE


@pytest.mark.parametrize(
    "case", ["cached", "offline", "openai", "mock", "local-folder", "config-fails"]
)
def test_no_disclosure_when_nothing_will_be_fetched(hub, rag_config, monkeypatch, tmp_path, case):
    """Review Focus 5."""
    if case == "cached":
        hub.cached.add(REPO)
    elif case == "offline":
        hub.offline = True
    elif case == "openai":
        rag_config.embedding_model = "openai/text-embedding-3-small"
    elif case == "mock":
        rag_config.embedding_model = "mock"
    elif case == "local-folder":
        rag_config.embedding_model = str(tmp_path)
    else:
        import tldw_chatbook.RAG_Search.simplified.active_config as active_config

        def broken(*args, **kwargs):
            raise RuntimeError("no profiles")

        monkeypatch.setattr(active_config, "resolve_active_rag_config", broken)
    assert disclosure.pending_model_download() is None


def test_a_mirror_endpoint_is_named(hub, rag_config, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example.org")
    found = disclosure.pending_model_download()
    assert found.source == "Hugging Face mirror hf-mirror.example.org"


def test_a_half_downloaded_model_is_still_disclosed(monkeypatch, tmp_path):
    """Review Focus 5. LOCAL EVIDENCE where ``huggingface_hub`` is absent (skips)."""
    hub_module = pytest.importorskip("huggingface_hub")
    cached = {"config.json"}

    def fake_try_to_load_from_cache(repo_id, filename, cache_dir=None, **kwargs):
        return f"/cache/{filename}" if filename in cached else None

    monkeypatch.setattr(hub_module, "try_to_load_from_cache", fake_try_to_load_from_cache)
    assert disclosure._model_cached(REPO, str(tmp_path)) is False
    cached.add("model.safetensors")
    assert disclosure._model_cached(REPO, str(tmp_path)) is True


def test_the_hub_repo_rule_is_the_wrappers_own(tmp_path):
    """One source: the wrapper decides mock/openai/local/alias; the probe asks it."""
    from tldw_chatbook.RAG_Search.simplified.embeddings_wrapper import (
        hub_repo_for_model,
        is_mock_embedding_model,
    )

    assert hub_repo_for_model("all-MiniLM-L6-v2") == REPO
    assert hub_repo_for_model("intfloat/e5-small-v2") == "intfloat/e5-small-v2"
    assert hub_repo_for_model("openai/text-embedding-3-small") is None
    for name in ("mock", "Mock-Embedding-Model", "mock/anything"):
        assert is_mock_embedding_model(name)
        assert hub_repo_for_model(name) is None
    assert hub_repo_for_model(str(tmp_path)) is None


class _RecordingService(FakeRAGService):
    """The real batch API (FakeRAGService), recording each embed."""

    def __init__(self, events: list):
        super().__init__()
        self._events = events

    async def index_batch_optimized(self, documents, show_progress=True, batch_size=32):
        self._events.append(("embed",))
        return await super().index_batch_optimized(documents, show_progress, batch_size)


@pytest.fixture
def shared_build(monkeypatch, rag_config):
    """The real ``get_shared_rag_service`` path; only its construction is recorded.

    ``create_rag_service`` is where a fresh profile's model loader runs, so the
    recorder stands exactly where the download would be.
    """
    import tldw_chatbook.RAG_Search.simplified as simplified_pkg

    events: list = []

    def build(**kwargs):
        events.append(("build",))
        return _RecordingService(events)

    monkeypatch.setattr(simplified_pkg, "create_rag_service", build)
    monkeypatch.setattr(ingestion_indexing, "_shared_service_build_lock", threading.Lock())
    ingestion_indexing.reset_shared_rag_service()
    try:
        yield events
    finally:
        ingestion_indexing.reset_shared_rag_service()


def _run_batches(tmp_path, events: list, *item_ids: str) -> None:
    indexer = IngestionIndexer(indexing_db=RAGIndexingDB(tmp_path / "rag_indexing.db"))
    indexer.set_preparation_notifier(lambda line: events.append(("line", line)))
    try:
        for item_id in item_ids:
            assert indexer.submit(_entry(item_id))
            assert indexer.wait_until_idle(15.0)
    finally:
        indexer.stop()


def test_the_line_is_up_before_the_shared_build_and_cleared_after_the_embed(
    hub, shared_build, tmp_path
):
    """AC#7, ruling Q1: line -> build (where the download is) -> embed -> clear."""
    _run_batches(tmp_path, shared_build, "1")
    assert shared_build == [("line", LINE), ("build",), ("embed",), ("line", None)]


def test_a_second_batch_after_the_build_says_nothing(hub, shared_build, tmp_path):
    """Review Focus 5: once the shared service exists its model is loaded."""
    _run_batches(tmp_path, shared_build, "1", "2")
    assert shared_build == [
        ("line", LINE),
        ("build",),
        ("embed",),
        ("line", None),
        ("embed",),
    ]


def test_a_cached_model_builds_without_a_line(hub, shared_build, tmp_path):
    hub.cached.add(REPO)
    _run_batches(tmp_path, shared_build, "1")
    assert shared_build == [("build",), ("embed",)]


def test_install_media_ingest_hook_installs_the_preparation_notifier():
    reset_ingestion_indexer()

    def notifier(line):
        return None

    try:
        install_media_ingest_hook(preparation_notifier=notifier)
        assert get_ingestion_indexer()._preparation_notifier is notifier
    finally:
        uninstall_media_ingest_hook()
        reset_ingestion_indexer()
```

Run: `$T plain t7-red Tests/RAG/test_model_download_disclosure.py` → collection ERROR `ImportError: cannot import name 'model_download_disclosure'` (stated reason: no disclosure exists). If `Tests.RAG.test_ingestion_indexing` trips `RecoveryRequired` locally, use `nu` mode and say so. (The order test would ALSO fail against a probe placed after `_get_service()` — `("build",)` before any `("line", …)` — which is the defect ruling Q1 names; keep that in mind if a reviewer proposes moving the probe.)

- [ ] **Step 2: Write the failing Library tests** — `Tests/Library/test_library_index_preparation.py`:

```python
"""TASK-34000.33 (L-33c): the queue's "Preparing search index" line.

The import row is already DONE when indexing starts, so the line is queue
state on the registry -- never a job, never persisted -- and reaches it from
the indexer's thread through ``app.call_from_thread``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tldw_chatbook.Library.library_ingest_jobs import (
    LibraryIngestJobRegistry,
    index_preparation_notifier,
)
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
)

LINE = "Preparing search index — one-time model download: m from Hugging Face…"
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_line_is_queue_state_with_one_notification_per_change():
    registry = LibraryIngestJobRegistry()
    notified: list[int] = []
    registry.add_listener(lambda: notified.append(1))

    registry.set_index_preparation(LINE)
    registry.set_index_preparation(LINE)
    assert registry.index_preparation == LINE
    assert notified == [1]
    assert registry.jobs() == ()

    registry.set_index_preparation(None)
    assert registry.index_preparation == ""
    assert notified == [1, 1]


def test_listeners_can_tell_a_preparation_change_from_a_job_change():
    """preflight-2a row 12: the line must not disarm a pending "Clear finished"."""
    registry = LibraryIngestJobRegistry()
    seen: list[bool] = []
    registry.add_listener(lambda: seen.append(registry.notifying_preparation_only))

    registry.set_index_preparation(LINE)
    registry.submit(source_path="/tmp/a.md")

    assert seen == [True, False]
    assert registry.notifying_preparation_only is False


class _App:
    def __init__(self, registry, *, running: bool = True):
        self.library_ingest_jobs = registry
        self.running = running
        self.marshalled: list[str] = []

    def call_from_thread(self, callback, *args):
        if not self.running:
            raise RuntimeError("App is not running")
        self.marshalled.append(callback.__name__)
        return callback(*args)


def test_the_notifier_marshals_onto_the_app_thread():
    registry = LibraryIngestJobRegistry()
    app = _App(registry)
    notify = index_preparation_notifier(app)

    notify(LINE)
    assert registry.index_preparation == LINE
    assert app.marshalled == ["set_index_preparation"]
    notify(None)
    assert registry.index_preparation == ""


def test_the_notifier_drops_the_line_when_the_app_is_not_running():
    registry = LibraryIngestJobRegistry()
    index_preparation_notifier(_App(registry, running=False))(LINE)
    assert registry.index_preparation == ""


def test_the_canvas_state_carries_the_line():
    state = build_library_ingest_state(
        (), form=LibraryIngestFormState(), index_preparation_line=LINE
    )
    assert state.index_preparation_line == LINE
    assert build_library_ingest_state((), form=LibraryIngestFormState()).index_preparation_line == ""


def test_the_app_passes_the_preparation_notifier_to_the_indexing_hook():
    """Wiring pin (source text, not behaviour); Task 8's live run is the behaviour proof."""
    tree = ast.parse((REPO_ROOT / "tldw_chatbook" / "app.py").read_text(encoding="utf-8"))
    hooks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "install_media_ingest_hook"
    ]
    assert len(hooks) == 1
    keyword = next(k for k in hooks[0].keywords if k.arg == "preparation_notifier")
    assert isinstance(keyword.value, ast.Call)
    assert getattr(keyword.value.func, "id", None) == "index_preparation_notifier"
    assert [a.id for a in keyword.value.args if isinstance(a, ast.Name)] == ["self"]
```

Run: `$T plain t7-red-lib Tests/Library/test_library_index_preparation.py` → collection ERROR `ImportError: cannot import name 'index_preparation_notifier'`.

- [ ] **Step 3: Write the failing Pilot tests** — `Tests/UI/test_library_ingest_index_preparation.py`:

```python
"""TASK-34000.33 (L-33c): the import queue shows the one-time model download."""

from __future__ import annotations

import pytest
from textual.widgets import Static

from Tests.UI.test_library_ingest_canvas import _CanvasHost, _default_form
from Tests.UI.test_library_ingest_tilde_path_and_enter_waits import _import_canvas
from Tests.UI.test_library_shell import (
    _active_library_screen,
    _wait_for_condition,
    _wait_for_library_shell,
    _wait_for_selector,
)
from tldw_chatbook.Library.library_ingest_state import build_library_ingest_state
from tldw_chatbook.Widgets.Library.library_ingest_canvas import LibraryIngestQueuePanel

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

SIZE = (160, 45)
LINE = (
    "Preparing search index — one-time model download: "
    "sentence-transformers/all-MiniLM-L6-v2 from Hugging Face…"
)


async def test_the_preparation_line_is_painted_in_the_queue_panel():
    state = build_library_ingest_state((), form=_default_form(), index_preparation_line=LINE)
    async with _CanvasHost(state).run_test(size=SIZE) as pilot:
        line = pilot.app.query_one("#library-ingest-index-preparation", Static)
        assert str(line.content) == LINE
        assert isinstance(line.parent, LibraryIngestQueuePanel)


async def test_the_queue_shows_the_registry_line_and_clears_it(tmp_path, monkeypatch):
    """Through the real Library screen (its one-line hand-off to the state)."""
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")

        app.library_ingest_jobs.set_index_preparation(LINE)
        line = await _wait_for_selector(screen, pilot, "#library-ingest-index-preparation")
        assert str(line.content) == LINE

        app.library_ingest_jobs.set_index_preparation(None)
        await _wait_for_condition(
            pilot,
            lambda: not screen.query("#library-ingest-index-preparation"),
            timeout=10.0,
            message="the preparation line outlived the download",
        )


async def test_the_line_does_not_disarm_a_pending_clear_finished(tmp_path, monkeypatch):
    """preflight-2a row 12: only a queue change disarms the two-press Clear finished."""
    submitted: list = []
    toasts: list[str] = []
    app, screen, host = _import_canvas(tmp_path, submitted, monkeypatch, toasts)
    async with host.run_test(size=SIZE) as pilot:
        screen = _active_library_screen(host)
        await _wait_for_library_shell(screen, pilot)
        await _wait_for_selector(screen, pilot, "#library-ingest-path")
        registry = app.library_ingest_jobs
        job_id = registry.submit(source_path="/data/inbox/done.md").job_id
        registry.mark_parsing(job_id)
        registry.mark_writing(job_id)
        registry.mark_done(job_id, media_id=1)

        clear = await _wait_for_selector(screen, pilot, "#library-ingest-clear-finished")
        clear.press()
        await _wait_for_condition(
            pilot, lambda: screen._ingest_state.clear_finished_armed, timeout=10.0,
            message="the first Clear finished press did not arm",
        )

        registry.set_index_preparation(LINE)
        await _wait_for_selector(screen, pilot, "#library-ingest-index-preparation")
        assert screen._ingest_state.clear_finished_armed is True
```

Run: `$T ui t7-red-ui Tests/UI/test_library_ingest_index_preparation.py` → all three FAIL (`TypeError: ... unexpected keyword argument 'index_preparation_line'`; `AttributeError: ... 'set_index_preparation'` twice).

- [ ] **Step 4: Create `tldw_chatbook/RAG_Search/model_download_disclosure.py`**

```python
"""Say so before search indexing downloads an embedding model (TASK-34000.33, L-33c).

The first import on a fresh profile builds the shared RAG service, and the
build itself fetches the embedding model from Hugging Face:
``RAGService.__init__`` embeds a probe text to learn the model's dimension.
The review saw ~15.7 s of undisclosed network egress in a local-first app.
``pending_model_download`` answers, BEFORE that build, from the same RAG
config the build will use, whether a download is about to happen -- so the
Library queue can name the model and its source while it runs.

Stdlib-only at import; the config, the wrapper's model rule and
``huggingface_hub`` are imported inside the probe. Tests patch
``_hub_offline``, ``_model_cached`` and ``_model_cache_dir`` (TASK-21562:
the suite runs with the hub offline, and its constant freezes at import).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

HUGGING_FACE = "Hugging Face"
_HUB_HOST = "huggingface.co"
#: Cached means its config AND one weights file: a half-finished earlier
#: download still fetches.
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


@dataclass(frozen=True)
class ModelDownloadDisclosure:
    """A download building the shared RAG service will start.

    Attributes:
        repo_id: The model repository, e.g.
            ``sentence-transformers/all-MiniLM-L6-v2``.
        source: Where it comes from (``"Hugging Face"`` or a named mirror).
    """

    repo_id: str
    source: str

    @property
    def line(self) -> str:
        """The queue line shown while the download runs."""
        return (
            "Preparing search index — one-time model download: "
            f"{self.repo_id} from {self.source}…"
        )


def pending_model_download(config: Any = None) -> ModelDownloadDisclosure | None:
    """Return the download building the shared RAG service would start, if any.

    Args:
        config: The RAG config the build will use; ``None`` resolves the
            active one (``resolve_active_rag_config``), as the shared build
            does for the indexer.

    Returns:
        ``None`` when nothing will be fetched: not a Hub model (mock,
        ``openai/``, a local folder -- the wrapper's own rule), the hub is
        offline or absent, or the model is cached. Never raises.
    """
    try:
        if config is None:
            from .simplified.active_config import resolve_active_rag_config

            config = resolve_active_rag_config()
        from .simplified.embeddings_wrapper import hub_repo_for_model

        repo_id = hub_repo_for_model(str(getattr(config, "embedding_model", "") or ""))
        if repo_id is None or _hub_offline():
            return None
        if _model_cached(repo_id, _model_cache_dir()):
            return None
        return ModelDownloadDisclosure(repo_id=repo_id, source=_hub_source())
    except Exception as exc:
        logger.debug(f"Model download probe failed: {type(exc).__name__}")
        return None


def _hub_offline() -> bool:
    try:
        from huggingface_hub import constants
    except ImportError:
        return True  # no hub client: nothing can be fetched through it
    return bool(getattr(constants, "HF_HUB_OFFLINE", False))


def _model_cache_dir() -> str:
    """The folder the shared build hands the embeddings wrapper (``rag_service.py:781``)."""
    from tldw_chatbook.config import get_model_cache_dir

    return str(get_model_cache_dir())


def _model_cached(repo_id: str, cache_dir: str | None) -> bool:
    from huggingface_hub import try_to_load_from_cache

    def cached(filename: str) -> bool:
        return isinstance(
            try_to_load_from_cache(repo_id, filename, cache_dir=cache_dir), str
        )

    return cached("config.json") and any(cached(name) for name in _WEIGHT_FILES)


def _hub_source() -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    host = urlsplit(endpoint).hostname if endpoint else None
    if not host or host == _HUB_HOST:
        return HUGGING_FACE
    return f"{HUGGING_FACE} mirror {host}"
```

- [ ] **Step 5: The wrapper's model rule as module functions** — `embeddings_wrapper.py`, directly after `_BARE_HF_MODEL_ID_ALIASES = {...}` (:148-150):

```python
#: Model names that select the deterministic mock backend (no model at all).
_MOCK_MODEL_NAMES = frozenset({"mock", "mock-embedding-model", "mock_embedding_model"})


def is_mock_embedding_model(model_name: str) -> bool:
    """True when ``model_name`` selects the deterministic mock backend."""
    name = str(model_name).lower()
    return name in _MOCK_MODEL_NAMES or name.startswith("mock/")


def hub_repo_for_model(model_name: str) -> Optional[str]:
    """The Hugging Face repo a model name loads from, or ``None`` (TASK-34000.33).

    ``None`` for the mock backend, an ``openai/`` model and a local model
    folder; otherwise the name, with known bare ids canonicalised exactly as
    ``_build_config`` does (``_BARE_HF_MODEL_ID_ALIASES``). Whether that repo
    is already cached is ``RAG_Search.model_download_disclosure``'s question.
    """
    name = str(model_name or "")
    if not name or is_mock_embedding_model(name) or name.startswith("openai/"):
        return None
    if os.path.isdir(os.path.expanduser(name)):
        return None
    return _BARE_HF_MODEL_ID_ALIASES.get(name, name)
```

And in `EmbeddingsServiceWrapper.__init__` replace the five-line `self._use_mock_backend = str(model_name).lower() in {...} or ...startswith("mock/")` with:

```python
        self._use_mock_backend = is_mock_embedding_model(model_name)
```

(One rule, used by the wrapper and the probe. `Optional` and `os` are already imported in this module.)

- [ ] **Step 6: Indexer** (`ingestion_indexing.py`)

`IngestionIndexer.__init__`, after `self._guidance_notifier: ... = None`:

```python
        self._preparation_notifier: Optional[Callable[[Optional[str]], None]] = None
```

After `set_guidance_notifier` add:

```python
    def set_preparation_notifier(
        self, notifier: Optional[Callable[[Optional[str]], None]]
    ) -> None:
        """Set the sink for the queue's "preparing the search index" line.

        TASK-34000.33 (L-33c): called with the line just before the shared
        RAG service is built when that build will download the embedding
        model, and with ``None`` once that batch is done. ``None`` unsets it.
        """
        self._preparation_notifier = notifier
```

Replace the head of `_process_batch` (from `service = self._get_service()` through `indexing_db = self._get_indexing_db()`) so the guarded method announces BEFORE the build and the old body moves, unchanged, under a new method:

```python
    @activation_async_guarded
    async def _process_batch(self, batch: List[Any]) -> None:
        # TASK-34000.33 (L-33c, ruling Q1): building the shared service is
        # where a fresh profile downloads the embedding model
        # (RAGService.__init__ embeds a probe text), so the line goes up
        # BEFORE _get_service() and comes down once this batch is indexed.
        announced = self._announce_model_download()
        try:
            service = self._get_service()
            if service is None:
                self._record_batch_failure(batch, "RAG service unavailable for indexing")
                return
            await self._index_batch_with(service, batch)
        finally:
            if announced:
                self._notify_preparation(None)

    async def _index_batch_with(self, service: Any, batch: List[Any]) -> None:
        """Hydrate and index one drained batch against ``service``."""
        indexing_db = self._get_indexing_db()
```

(everything that followed `indexing_db = self._get_indexing_db()` stays exactly as it was, now the body of `_index_batch_with`; it runs inside the guarded `_process_batch` task, so the activation scope still covers it). Add after `_notify_guidance`:

```python
    def _announce_model_download(self) -> bool:
        """Show the download line when building the shared service will fetch a model.

        Nothing to announce when no notifier is set, when this indexer was
        given its own service, or when the shared service already exists
        (its model is loaded). Otherwise the probe reads the same RAG config
        the shared build will use.

        Returns:
            True when the line was shown (the caller clears it afterwards).
        """
        if self._preparation_notifier is None or self._service is not None:
            return False
        if peek_shared_rag_service() is not None:
            return False
        from .model_download_disclosure import pending_model_download

        disclosure = pending_model_download()
        if disclosure is None:
            return False
        logger.info(
            f"Indexing will download embedding model {disclosure.repo_id} "
            f"from {disclosure.source} (one time)"
        )
        self._notify_preparation(disclosure.line)
        return True

    def _notify_preparation(self, line: Optional[str]) -> None:
        notifier = self._preparation_notifier
        if notifier is None:
            return
        try:
            notifier(line)
        except Exception as e:
            logger.debug(f"Index preparation notifier raised: {type(e).__name__}")
```

`install_media_ingest_hook`: add the parameter `preparation_notifier: Optional[Callable[[Optional[str]], None]] = None,`, its docstring entry ("preparation_notifier: (TASK-34000.33) Optional callable shown a line before a shared-service build that will download the embedding model, then ``None``."), and inside `with _hook_lock:` after the guidance block:

```python
        if preparation_notifier is not None:
            try:
                get_ingestion_indexer().set_preparation_notifier(preparation_notifier)
            except Exception as e:
                logger.debug(
                    f"Could not install indexing preparation notifier: {type(e).__name__}"
                )
```

- [ ] **Step 7: Registry line + notifier factory** (`library_ingest_jobs.py`)

In `LibraryIngestJobRegistry.__init__`, after `self._store: IngestJobStore | None = None`:

```python
        # TASK-34000.33 (L-33c): the queue's "Preparing search index" line --
        # queue state, not a job (the import is DONE when indexing starts),
        # and never persisted.
        self._index_preparation: str = ""
        self._notifying_preparation_only = False
```

Directly before `    # -- listeners ---` add:

```python
    @property
    def index_preparation(self) -> str:
        """The current search-index preparation line, ``""`` when none."""
        return self._index_preparation

    @property
    def notifying_preparation_only(self) -> bool:
        """True while listeners run for a preparation-line change alone.

        A listener that reacts to QUEUE changes (the "Clear finished"
        two-press disarm) skips this one; nothing about any job changed.
        """
        return self._notifying_preparation_only

    def set_index_preparation(self, line: str | None) -> None:
        """Show (or clear, with ``None``) the search-index preparation line.

        UI-thread only, like every mutator; the indexer's thread reaches it
        through ``index_preparation_notifier``. A no-op change notifies nobody.
        """
        value = (line or "").strip()
        if value == self._index_preparation:
            return
        self._index_preparation = value
        self._notifying_preparation_only = True
        try:
            self._notify_listeners()
        finally:
            self._notifying_preparation_only = False
```

Module level, after `is_cancellable_queued_member` (Task 6):

```python
def index_preparation_notifier(app: Any) -> Callable[[str | None], None]:
    """Build the indexer-thread callback that shows ``app``'s preparation line.

    TASK-34000.33 (L-33c). The RAG indexer runs on its own thread and the
    registry is UI-thread only, so the line is marshalled through
    ``app.call_from_thread``. With no running app loop (not started yet, or
    shutting down) the line is dropped: the log records the download.

    Args:
        app: The running application (it owns ``library_ingest_jobs``).

    Returns:
        A callable taking the line, or ``None`` to clear it.
    """

    def notify(line: str | None) -> None:
        registry = getattr(app, "library_ingest_jobs", None)
        set_line = getattr(registry, "set_index_preparation", None)
        if not callable(set_line):
            return
        try:
            app.call_from_thread(set_line, line)
        except Exception as exc:
            logger.debug(f"Index preparation line not shown: {type(exc).__name__}")

    return notify
```

Controller (`library_ingest_controller.py`, `_handle_library_ingest_registry_changed` :1224-1226) — replace

```python
        # (task-2015) Any registry mutation disarms a pending two-press
        # "Clear finished": the queue the user armed against just changed.
        self._library_ingest_clear_finished_armed = False
```

with:

```python
        # (task-2015) Any registry mutation disarms a pending two-press
        # "Clear finished": the queue the user armed against just changed.
        # TASK-34000.33: the search-index line is not a queue change.
        if not getattr(registry, "notifying_preparation_only", False):
            self._library_ingest_clear_finished_armed = False
```

- [ ] **Step 8: State, canvas, screen, app**

`library_ingest_state.py`: after `start_label: str = START_IMPORT_LABEL` (Task 5) in `LibraryIngestCanvasState`:

```python
    #: TASK-34000.33 (L-33c): "Preparing search index — one-time model
    #: download: <model> from <source>…" while a first import's indexing
    #: downloads the embedding model; ``""`` otherwise.
    index_preparation_line: str = ""
```

`build_library_ingest_state`: add the keyword `index_preparation_line: str = "",` after `analyze_running: bool = False,`, an Args entry ("index_preparation_line: (TASK-34000.33) The registry's preparation line; non-text is treated as none."), and in the returned `LibraryIngestCanvasState(...)`:

```python
        index_preparation_line=(
            index_preparation_line if isinstance(index_preparation_line, str) else ""
        ),
```

Canvas `LibraryIngestQueuePanel.compose`, directly after the `if state.latest_batch_line:` block:

```python
        if state.index_preparation_line:
            # TASK-34000.33 (L-33c): the one-time embedding-model download a
            # first import starts, named with its source; cleared when done.
            yield Static(
                state.index_preparation_line,
                id="library-ingest-index-preparation",
                markup=False,
            )
```

`library_screen.py`, in `_build_library_ingest_state`'s `return build_library_ingest_state(...)`, after `analyze_running=getattr(self._media_state, "analyze_running", False),` add exactly one line:

```python
            index_preparation_line=getattr(registry, "index_preparation", ""),
```

`app.py` (:2196-2201 after Task 2) becomes:

```python
                from .Library.library_ingest_jobs import index_preparation_notifier
                from .RAG_Search.ingestion_indexing import install_media_ingest_hook

                install_media_ingest_hook(
                    failure_notifier=self._notify_rag_indexing_failure,
                    guidance_notifier=self._notify_rag_indexing_guidance,
                    preparation_notifier=index_preparation_notifier(self),
                )
```

- [ ] **Step 9: Ratchet rows**

app.py: measure (expect Task 2's value + 2); above the row add `# 2026-12-03, TASK-34000.33 L-33c (same owner decision): the indexing hook gets the queue's model-download notifier: <T2 value> -> <measured>.` and set the row.
library_screen.py (`Tests/Architecture/test_screen_size_ratchet.py:1765`): add above it

```python
    #: 2026-12-03, TASK-34000.33 L-33c (owner decision: expand limits, don't
    #: contort code): the ingest state build hands the registry's
    #: model-download line to the queue: 33570 -> 33571 lines, methods
    #: unchanged (measured).
```

and set `("LibraryScreen", <measured>, 1316)` after measuring with `wc -l` (expect 33571).
Controller: measure; above its row add `# 2026-12-03, TASK-34000.33 L-33c (same owner decision): a preparation-line change does not disarm "Clear finished": <T6 value> -> <measured> (measured).` and set the row.

- [ ] **Step 10: Run green**

`$T plain t7 Tests/RAG/test_model_download_disclosure.py Tests/Library/test_library_index_preparation.py` → all pass (read the count; the half-download test skips only without huggingface_hub).
`$T ui t7-ui Tests/UI/test_library_ingest_index_preparation.py Tests/UI/test_library_ingest_batch_cancel.py Tests/UI/test_library_ingest_canvas.py` → pass.
`$T nu t7-rag Tests/RAG/test_ingestion_indexing.py Tests/Backup_Recovery/test_rag_projection_lifetimes.py Tests/RAG/simplified/test_embeddings_wrapper.py Tests/RAG/test_embedding_content_hash_cache.py Tests/Library/test_library_ingest_state.py Tests/Library/test_library_ingest_jobs.py` → pass (compare reds with dev).
`$T nu t7-arch Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_library_ingest_wiring.py` → pass.
ADR-097 run → passes; record the line.
Inventory: new `logger.info`/`logger.debug` calls in `ingestion_indexing.py`, `library_ingest_jobs.py`, `model_download_disclosure.py` → run the checker, read the rows (exactly those three files), then `--write`; run `Tests/Architecture/test_persistent_diagnostic_inventory.py` (nu) → pass.
**Mutation check (ruling Q1):** move the `announced = self._announce_model_download()` line to after `service = self._get_service()` (inside the `try`) → `test_the_line_is_up_before_the_shared_build...` must FAIL with `("build",)` ahead of the line (and the line missing, since the build now exists); restore with Edit.

- [ ] **Step 11: User Guide** — Queue bullet, after the Cancel remaining sentence (Task 6), add:

```markdown
  The first import on a profile with no search model yet also downloads
  one — once, from Hugging Face. While it does, a line under the queue's
  "Latest run" line reads "Preparing search index — one-time model
  download: sentence-transformers/all-MiniLM-L6-v2 from Hugging Face…"
  (the model and source your settings name); it goes away when the model
  is ready. The import itself has already finished by then.
```

- [ ] **Step 12: Ruff and commit**

`uvx ruff@0.16.6 check tldw_chatbook/RAG_Search/model_download_disclosure.py tldw_chatbook/RAG_Search/simplified/embeddings_wrapper.py tldw_chatbook/RAG_Search/ingestion_indexing.py tldw_chatbook/Library/library_ingest_jobs.py tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/UI/Screens/library_screen.py tldw_chatbook/app.py Tests/RAG/test_model_download_disclosure.py Tests/Library/test_library_index_preparation.py Tests/UI/test_library_ingest_index_preparation.py --select F` → clean.

```bash
cd $WT && git add tldw_chatbook/RAG_Search/model_download_disclosure.py tldw_chatbook/RAG_Search/simplified/embeddings_wrapper.py tldw_chatbook/RAG_Search/ingestion_indexing.py tldw_chatbook/Library/library_ingest_jobs.py tldw_chatbook/Library/library_ingest_state.py tldw_chatbook/Widgets/Library/library_ingest_canvas.py tldw_chatbook/UI/Library_Modules/library_ingest_controller.py tldw_chatbook/UI/Screens/library_screen.py tldw_chatbook/app.py Tests/RAG/test_model_download_disclosure.py Tests/Library/test_library_index_preparation.py Tests/UI/test_library_ingest_index_preparation.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py Docs/security/production-diagnostic-inventory.json Docs/User_Guide/library/import-and-export.md
git commit -m "feat(library): disclose the first import's model download (TASK-34000.33 L-33c)

A fresh profile's first import fetched an embedding model from Hugging
Face -- inside the shared RAG service's construction -- with nothing on
screen. Before that build, when the configured model is not cached, the
indexer now puts one line on the import queue naming the model and its
source, and clears it when the batch is done.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Task 8: AC#9 live verification and close-out (run by the controller)

This task is a checklist, not an implementer dispatch. Shell: zsh. Set once:

```zsh
WT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2a
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
S=$WT/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/p2a
T=$S/t.sh
L=$S/live; mkdir -p $L
F=$HARN/fixtures/p2a-import
```

### 8.1 Fixtures (outside any run profile)

- [ ] `rm -rf $F && mkdir -p $F/import-docs $F/bulk60`
- [ ] `cp $WT/Tests/Local_Ingestion/fixtures/import-docs/web-page-spaced-repetition.html $WT/Tests/Local_Ingestion/fixtures/import-docs/article-local-first.md $F/import-docs/`
- [ ] Write `$S/make_review_pdf.py` (imports pymupdf only; same content as `write_review_pdf` in Task 4):

```python
"""Write the review's PDF (Title/Author metadata) to argv[1]. pymupdf only."""
import sys

import pymupdf

document = pymupdf.open()
page = document.new_page()
page.insert_text((72, 72), "Retrieval practice improves long-term retention.", fontsize=12)
page.insert_text((72, 96), "Testing yourself beats rereading for durable learning.", fontsize=11)
document.set_metadata(
    {"title": "Retrieval practice improves long-term retention", "author": "R. Researcher"}
)
document.save(sys.argv[1])
document.close()
```

  then `$PY -I $S/make_review_pdf.py $F/import-docs/paper-retrieval-practice.pdf && $PY -I -c "import sys, pymupdf; print(pymupdf.open(sys.argv[1]).metadata)" $F/import-docs/paper-retrieval-practice.pdf` → title and author printed.
- [ ] `for n in $(seq -w 1 60); do printf '# Bulk note %s\n\nBody of bulk note %s.\n' $n $n > $F/bulk60/bulk-$n.md; done; ls $F/bulk60 | wc -l` → 60.

### 8.2 Live run at 160x45, then 100x30 (fresh profile each; empty Hugging Face cache)

For `SOCK=p2a-160 COLS=160 ROWS=45`, then `SOCK=p2a-100 COLS=100 ROWS=30`:

- [ ] Launch with the hub reachable and every HF cache variable unset (launch.sh isolates HOME/XDG/TLDW_CONFIG_PATH/keyring; the run's HF cache and `~/.local/share/tldw_cli/models/embeddings` therefore start empty): `env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_HOME -u HF_HUB_CACHE -u HF_ENDPOINT APP_WT=$WT $HARN/launch.sh $SOCK $COLS $ROWS`
- [ ] `P=$HARN/runs/$SOCK; find $P -path '*models--*' | wc -l` → 0 (empty cache, recorded).
- [ ] Wait for the app; if "Check model lists online?" shows, `$HARN/click.sh $SOCK "Don't check"`. `$HARN/click.sh $SOCK "⌃3 Library"` (fallback label `"3 Library"`), then `$HARN/click.sh $SOCK "Import…"`.
- [ ] **Chip before the check (AC#4), its own run — no Enter here:** `tmux -L $SOCK send-keys -l "$F/import-docs/paper-retrieval-practice.pdf"; $HARN/cap.sh $SOCK $L $SOCK-01-chip-typed` → footer reads `enter check, then import` (if it already reads `enter start import`, the 0.8 s debounce beat the capture: clear the field with `$HARN/click.sh $SOCK "Clear"` and retake). After ~2 s `$HARN/cap.sh $SOCK $L $SOCK-02-chip-checked` → `enter start import`; the Start button reads `Start import`. Then `tmux -L $SOCK send-keys Enter` (one press on a current verdict imports).
- [ ] **Disclosure and clean tab bar (AC#6, AC#7, TASK-34100.44 AC#4):** start a background capture loop (Bash `run_in_background`; foreground sleep is blocked):

```zsh
for i in $(seq -w 1 30); do $HARN/cap.sh $SOCK $L $SOCK-05-download-$i; sleep 1; done
```

  Read the captures: at least one shows `Preparing search index — one-time model download: … from Hugging Face…` in the queue; none contains `unauthenticated`, `HF_TOKEN` or `[WARNING`; row 2 of every capture still begins with the tab bar (`sed -n 2p` contains `⌃1 Home`). After the download the line is gone.
- [ ] Import the HTML and the Markdown file the same way (one path at a time, Enter after the chip reads `start import`).
- [ ] **Titles (AC#1):** `sqlite3 $P/data/nl_review/tldw_chatbook_media_v2.db "select id,title,author,type,length(content) from Media order by id"` → `Retrieval practice improves long-term retention | R. Researcher | pdf`, `Spaced repetition, explained | N. Ahmed | html`, `The case for local-first software | Unknown | plaintext`. Save to `$L/$SOCK-07-db-rows.txt`.
- [ ] **Clean HTML (AC#2):** open Media, select "Spaced repetition, explained", `$HARN/cap.sh $SOCK $L $SOCK-08-html-reader` → the heading appears once, `| 1 | 1 |` and `| 2 | 3 |` rows, no "Site navigation that should be stripped".
- [ ] **Search evidence (AC#3):** type `stripped` in the rail's "Search Library…" and Enter; `$HARN/cap.sh $SOCK $L $SOCK-09-search-stripped` → the web page is not a hit.
- [ ] **Folder chip before the check — separate run, no Enter (ruling Q5):** back to Import, `tmux -L $SOCK send-keys -l "$F/bulk60"; $HARN/cap.sh $SOCK $L $SOCK-10a-folder-typed` → footer `enter check, then import`, Start reads `Start import`; after ~2 s `$HARN/cap.sh $SOCK $L $SOCK-10b-folder-checked` → summary `60 files ·`, footer `enter import 60 files`, Start reads `Import 60 files`. Then `$HARN/click.sh $SOCK "Clear"` (empties the field and the verdict; nothing imported — confirm the queue is unchanged in the next capture).
- [ ] **Folder two-step, racing the 0.8 s debounce (AC#4, owner ruling):** type the path and press Enter in ONE tmux call so the press lands before any check: `tmux -L $SOCK send-keys -l "$F/bulk60" \; send-keys Enter`; once the check has landed, `$HARN/cap.sh $SOCK $L $SOCK-10c-folder-first-enter` → summary `60 files ·`, footer `enter import 60 files`, Start `Import 60 files`, and the queue holds no bulk60 rows (the armed press did not import). Then `tmux -L $SOCK send-keys Enter` (the second press imports).
- [ ] **Batch cancel (AC#5):** immediately `$HARN/cap.sh $SOCK $L $SOCK-11-bulk-running && $HARN/click.sh $SOCK "Cancel remaining"` → header shows `Cancel remaining (N)` before the click. `$HARN/cap.sh $SOCK $L $SOCK-12-after-cancel` → header `… · M cancelled`, no Cancel button. Capture the toast with a short background loop → `Import finished — K imported · M cancelled`, where K counts the files that were already done or running. If the batch finished before the click (no button), re-run with a 300-file folder and record why.
- [ ] **Logs only (AC#6):** `grep -n "unauthenticated requests\|kept off the terminal\|will download embedding model" $P/data/nl_review/tldw_cli_app.log` → the HF warning (if it was raised) and the disclosure line are in the log; the disclosure's timestamp precedes the `Loaded model` line.
- [ ] Quit (`tmux -L $SOCK send-keys C-q`), then `tmux -L $SOCK kill-server`.

### 8.3 Gates

- [ ] UI census: append to `scripts/ui_pr_gate_census.txt`

```text
# TASK-34000.33 (polish-2a): Import Enter chip, batch cancel, index-preparation line.
Tests/UI/test_library_ingest_enter_chip.py
Tests/UI/test_library_ingest_batch_cancel.py
Tests/UI/test_library_ingest_index_preparation.py
```

  and after the last `MINIMUM_FILES = 3107` in `scripts/check_ui_pr_gate_census.py`:

```python
# 2026-12-03, TASK-34000.33 polish-2a (branch fix/task-34000-polish-2a-import, PR #<n>):
# register the Import Enter-chip, batch-cancel and index-preparation Pilots.
# The floor is the measured entry count.
MINIMUM_FILES = <measured>
```

  (measured: `grep -v '^#' scripts/ui_pr_gate_census.txt | grep -c .`, expected 3110 if dev has not grown; write the PR number once the PR exists, the branch name alone until then).
- [ ] `cd $WT && env PYTHON=$PY TLDW_CONFIG_PATH=$S/cfg/config.toml XDG_CONFIG_HOME=$S/xc XDG_DATA_HOME=$S/xd PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring ./scripts/preflight.sh` → all checks pass. If the diagnostic inventory reports drift, read the rows it names before any `--write` (Tasks 1 and 7 should have left it clean).
- [ ] ADR-097: `$T nu adr-final -s -p no:xdist Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget` → pass (dev 6d60c2b7b1 read 425,539 / 427,830 on 2026-12-03; record the head's line beside it); also `$T nu boot -p no:xdist Tests/Performance/test_ui_ready_module_census.py Tests/Performance/test_app_import_weight.py` → pass. A breach stops the PR for owner sign-off.
- [ ] Ruff: `uvx ruff@0.16.6 check tldw_chatbook --select F | tail -1` → clean; `env PATH=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-1a/.superpowers/sdd/2026-10-24-task-34000-polish-1/scratch/ruffbin:$PATH $PY Tests/lint/ruff_gate.py` → no rule over baseline.
- [ ] Every new test file, CI-shaped: `$T plain new-nu Tests/Utils/test_fd_protection.py Tests/Local_Ingestion/test_html_article_text.py Tests/Local_Ingestion/test_import_document_titles.py Tests/Library/test_library_ingest_enter_hint.py Tests/Library/test_library_ingest_cancel_remaining.py Tests/Library/test_library_index_preparation.py Tests/RAG/test_model_download_disclosure.py` and `$T ui new-ui -n 4 Tests/UI/test_library_ingest_enter_chip.py Tests/UI/test_library_ingest_batch_cancel.py Tests/UI/test_library_ingest_index_preparation.py` → read nonzero pass counts.
- [ ] **AC#8 evidence — what PR CI pins (ruling Q5).** PR CI (dev-light) has no trafilatura or pymupdf, so the LOCAL EVIDENCE tests skip there; each AC#8 item must still have a pin that runs in PR CI. Record this table in the Implementation Notes, and prove the CI shape by running the CI-only selection once: `$T plain ac8-ci Tests/Local_Ingestion/test_html_article_text.py -k fallback` and `$T plain ac8-ci2 Tests/Local_Ingestion/test_import_document_titles.py -k "not real_pdf and not url"` → nonzero passes, no skips.

  | AC#8 item | PR-CI pin (runs with `-e .` only) | Local evidence only (skips in PR CI) |
  |---|---|---|
  | metadata titles | `test_import_document_titles.py`: `test_blank_title_pdf_takes_metadata_title_and_author` (real-result-shape fake `process_pdf`), the HTML/og:title/h1 and Markdown tests, the pdf, html and markdown arms of `test_user_entered_title_and_author_always_win`, the guards | `test_blank_title_pdf_takes_metadata_from_a_real_pdf` (pymupdf), the `…always_win` url arm (trafilatura) |
  | HTML boilerplate stripping and table rows | `test_html_article_text.py` `[fallback]` arms (drop chrome, heading once, table rows, article-own header, AC#3 evidence) | the `[trafilatura]` arms; `test_same_page_from_file_and_url_yields_equivalent_text` (AC#2's file≡URL sentence) |
  | Enter-chip honesty | `Tests/UI/test_library_ingest_enter_chip.py` (5 Pilots, incl. the Start press), `Tests/Library/test_library_ingest_enter_hint.py` | — |
  | batch cancel | `Tests/Library/test_library_ingest_cancel_remaining.py`, `Tests/UI/test_library_ingest_batch_cancel.py` | — |
  | stderr during a running app never reaches the terminal | `Tests/Utils/test_fd_protection.py` (capfd); the logging-record half: `Tests/Utils/test_worker_thread_log_echo.py` (TASK-34100.44, on dev) | — |

  AC#7's order pin (`test_the_line_is_up_before_the_shared_build…`) runs in PR CI too; only `test_a_half_downloaded_model_is_still_disclosed` needs `huggingface_hub` (installed when the light job adds `embeddings_rag`).
- [ ] Light-tier selection, run whole (a red shared with dev still fails the PR):

```zsh
cd $WT && $PY - <<'EOF'
import subprocess, sys
from pathlib import Path
sys.path.insert(0, "scripts/ci")
from tier_policy import changed_paths, select_changes
base = subprocess.check_output(["git", "merge-base", "origin/dev", "HEAD"], text=True).strip()
head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
plan = select_changes(changed_paths(base, head), Path.cwd())
print(plan["reason"])
print("\n".join(plan["targets"]))
EOF
```

  Run every selected UI file with `$T ui light-ui -n 4 <files>` and the rest with `$T nu light-nu -n 4 <files>`; for each red run the same id with `ROOT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.p2a-dev`. Fix any red on the branch (or stop editing the file that drags it in) before arming.
- [ ] Paired shell (push-to-dev only file): `$T ui sh-head -n 4 Tests/UI/test_library_shell.py` and `ROOT=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.p2a-dev $T ui sh-dev -n 4 Tests/UI/test_library_shell.py`; the head's red ids must be a subset of dev's.
- [ ] Collect-only: `$T nu collect --collect-only Tests | tail -2` → no collection errors.

### 8.4 Close-out

- [ ] Task file: `backlog task edit 34000.33 --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 --check-ac 6 --check-ac 7 --check-ac 8 --check-ac 9` and `--notes` with: approach per finding (L-33a private sink + 16 KiB-capped log; L-33b owned by TASK-34100.44 on dev; L-21 shared `html_article_text` with trafilatura/markdownify arms; L-20 `document_titles` resolver after the processor; L-30a `ingest_enter_hint` on the controller's own predicates (now delegating to `library_ingest_state`) + owner rulings 2026-12-03 folders two-step for Enter and Start; L-30b `cancel_queued_batch` + header button + receipt; L-33c `model_download_disclosure` decided before the shared build + queue line), the decisions (placeholder "Defaults to source name" kept because `test_library_shell.py` pins it and must not be edited; URL imports still require trafilatura; `library_screen.py` +2 lines and the ratchet raises), the AC#8 CI-pin table above, the residuals (the parse-pool `redirect_stderr(sys.__stderr__)` window at `app_ingest_queue.py:1934-1937` still lets a RAW non-logging write from another thread reach the terminal, and native writes to fd 2 bypass both fixes; `app_ingest_queue.py` was out of scope), modified/added files, and the evidence (live capture names under `$L` at both sizes, the branch head and date). Verify with `backlog task 34000.33 --plain`.
- [ ] TASK-34100.44: no edit here. Superseded 2026-12-10: TASK-34100.44 fixed the worker-thread log echo on dev by its own PR (`WorkerQuietTextualHandler` in `Logging_Config.py`, pinned by `Tests/Utils/test_worker_thread_log_echo.py`), so this plan's Task 2 duplicated it; its commits were dropped when the branch was rebased onto dev 2fc70869d4, and TASK-34100.44's task file is dev's.
- [ ] Lessons (DoD #10), prepend to `backlog/docs/lessons-testing-evidence.md`:

```markdown
## A fake processor result with a top-level title hid that blank-title imports never read PDF metadata (TASK-34000.33, 2026-12-03)

**Incident.** Every PDF imported with Title blank was filed under its file name and authored "Unknown". Two causes stacked: the stem was filled in before `process_pdf` ran, and the normaliser read `result["title"]`/`result["author"]`, while the real `process_pdf` reports them only under `result["metadata"]`. The tests stayed green because their fakes (`_make_pdf_result` in `Tests/Local_Ingestion/test_local_file_ingestion.py`, the parse-worker stub) returned a top-level `title` the real function never returns.

**What to do.** Build a processor fake from the processor's own return statement, not from what the consumer reads, and keep one real-library arm (`pytest.importorskip`) beside it. A fake shaped like the consumer's expectation pins the bug in place.
```

- [ ] Commit the census, task files and lesson:

```bash
cd $WT && git add scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py "backlog/tasks/task-34000.33 - Library-import-real-document-titles-clean-local-HTML-cancellable-batches-disclosed-model.md" "backlog/tasks/task-34100.44 - Library-warnings-raised-on-worker-threads-print-over-the-running-TUI.md" backlog/docs/lessons-testing-evidence.md
git commit -m "chore(library): register polish-2a Pilots, close TASK-34000.33 evidence and TASK-34100.44 (TASK-34000.33)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

## Self-review notes (writing-plans checklist)

1. **Spec coverage.** AC#1 → Task 4 (+ Task 3's `HtmlArticle.title`); AC#2 → Task 3; AC#3 → Task 3 (`test_search_evidence...`); AC#4 → Task 5; AC#5 → Task 6; AC#6 → Tasks 1–2; AC#7 → Task 7; AC#8 → the RED steps of Tasks 1–7 (metadata titles T4, boilerplate + table rows T3, Enter-chip honesty T5, batch cancel T6, stderr during a running app T1 + T2); AC#9 → Task 8.2. TASK-34100.44 → Task 2 + Task 8.4. Owner rulings → Global Constraints and Task 5's header.
2. **Placeholders.** `<measured>`, `<T5 value>`, `<T6 value>`, `<T2 value>` and `PR #<n>` are values read at execution time from `wc -l`/the census/the opened PR, each with the command that produces it; no step lacks its code.
3. **Type consistency.** The Enter rule lives in `Library/library_ingest_state.py` (T5): `ingest_enter_hint(*, path, precheck_current, rechecks, start_enabled, source_is_folder, import_count)`, fed by the controller predicates `_library_ingest_preflight_is_current()` / `_library_ingest_gate_is_shut_by_the_precheck(state=None)`, which delegate to `ingest_precheck_is_current(form)` / `ingest_gate_shut_by_the_precheck(state)`; the submit uses `ingest_verdict_is_path_problem(form)` and the builder's `start_label` uses `ingest_precheck_is_current` + `folder_import_count` + `start_import_files_label`. `_library_ingest_shortcuts_for_current_state(self, state=None)` and `_resync_library_ingest_footer(self, state=None)` keep their names in T6/T7. `INGEST_CANCEL_BATCH_ID_PREFIX` is defined in `Library/library_ingest_state.py` and imported by both canvas and controller. `is_cancellable_queued_member(job, batch_id)` (T6) is used by the state builder (T6); `index_preparation_notifier(app)`, `set_index_preparation(line)` and `notifying_preparation_only` (T7) sit beside it in `library_ingest_jobs`. T7's probe is `pending_model_download(config=None)` (called with no argument by `IngestionIndexer._announce_model_download`, before `_get_service()`), asking `embeddings_wrapper.hub_repo_for_model(name)`, the same rule `EmbeddingsServiceWrapper.__init__` now uses via `is_mock_embedding_model`. `HtmlArticle.page_title/title/author` (T3) are what T4's URL and HTML code read.
4. **Review Focus.** Each of the five lines has its named test in the owning task (T3, T4 ×2, T6, T7).
5. **Pre-flight amendments (2026-12-03, `preflight-2a.md` §1-4 and rulings Q1-Q5).** T7 announces before the shared build and is tested through the real shared-build path (Q1, rows 13/§2-T7); ADR-097 text states dev passes (Q2, row 16); T1 adds only the loguru import (Q3); T5 has one source for the Enter rule, covers the Start press with a test, and updates every "enter check this path" in the guide (Q4, row 8, §3.3); local-evidence tests are labelled and the CI pins tabled in T8 (Q5, §2-T3/T4); T8.2 races the debounce in its own step (row 14); line-number drifts fixed (§4); literal BOM characters replaced by `chr(0xFEFF)` (§2-T4); T2 records the parse-pool residual (§2-T2); T5 reads `state.show_retry_last` instead of copying the job list per keystroke (§2-T5); T6 records the `Z`/`+00:00` and focus-stop risks (§2-T6); T7's preparation line no longer disarms "Clear finished" (row 12).
