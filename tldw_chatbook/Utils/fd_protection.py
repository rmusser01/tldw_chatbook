"""Shared file-descriptor protection for macOS subprocess-spawning issues.

task-640 item 5: this function used to be duplicated verbatim in three
places (``Embeddings/Embeddings_Lib.py``, ``Local_Ingestion/
transcription_service.py``, ``TTS/backends/higgs.py``; ``TTS/backends/
chatterbox.py`` imported its copy from ``Embeddings_Lib.py``) -- every fix
to it (the ``closefd=False`` fix and the ``created_out``/``created_err``
tracking fix, both task-641 round 3) had to land 3 times. It now lives here
once; all four call sites import it from this module instead.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import contextmanager

from loguru import logger

__all__ = ["protect_file_descriptors"]

# task-640 item 4: protect_file_descriptors() mutates GLOBAL process state
# (sys.stdout/sys.stderr/sys.stdin/os.environ) with no synchronization of
# its own. Two threads calling it concurrently (e.g. two worker threads
# each loading a HuggingFace model at once -- RAG embeddings + Chatterbox/
# Higgs TTS are all real call sites) can interleave their save/reassign/
# restore sequences: thread A saves the "original" streams, thread B
# reassigns them again before A's protected region is done, and either
# thread's `finally` can restore the WRONG "original" for the other,
# leaving sys.stdout/stderr pointed at an already-closed wrapper. This lock
# is held for the ENTIRE context-manager body below -- not just the
# sys.stdout/stderr swap at entry -- because the hazard spans the whole
# protected region: the actual model-loading call happens at the `yield`,
# and that is exactly the window a second caller must not be allowed to
# start its own save/reassign into. A plain (non-reentrant) Lock is used
# deliberately: every known call site wraps a single, non-recursive
# operation (a `from_pretrained()`-style call), so there is no legitimate
# same-thread nesting to accommodate -- if one ever appeared, a plain Lock
# fails loudly (deadlock) rather than an RLock silently granting the inner
# call access to a half-restored outer state.
#
# Known cross-feature cost of a process-wide lock (task-640 review,
# accepted for this wave, not fixed): this is one lock shared by every
# call site, not scoped per-feature -- `TTS/backends/chatterbox.py` wraps
# its FULL audio-generation call (`self.model.generate(...)`, not just
# the model-load) in `protect_file_descriptors()` at two sites, so a
# single long Chatterbox generation can hold this lock for as long as
# generation takes (potentially minutes for long text). For that entire
# window, every OTHER caller -- a RAG embedding model load, a
# transcription model load, or a concurrent Higgs/second Chatterbox
# generation -- blocks waiting for the lock, even though none of them
# touch the same audio model. This is a real, currently-accepted
# regression in cross-feature concurrency versus the pre-lock behavior
# (where at worst streams could race, but callers never serialized on
# each other); narrowing `protect_file_descriptors()`'s callers to just
# the actual model-load/subprocess-spawn moment (not the full generation
# call) instead of holding the lock across unrelated, potentially slow
# work is a follow-up, not addressed here.
_fd_protection_lock = threading.Lock()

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


def _read_captured_output(sink) -> tuple[bytes, int] | None:
    """Read back what a protected call printed, before the sink is closed.

    Args:
        sink: The stream ``_open_capture_sink`` returned.

    Returns:
        ``(head, size)``: at most ``CAPTURED_OUTPUT_LOG_CAP_BYTES`` bytes from
        the start, and the total size written. ``None`` for a ``devnull``
        sink (write-only), an empty one, or one that cannot be read.
    """
    try:
        if sink.closed or not sink.readable():
            return None
        sink.flush()
        size = os.fstat(sink.fileno()).st_size
        if not size:
            return None
        sink.buffer.seek(0)
        return sink.buffer.read(CAPTURED_OUTPUT_LOG_CAP_BYTES), size
    except (OSError, ValueError):
        return None


def _log_captured_output(data: bytes, size: int) -> None:
    """Send what a protected call printed to the log, bounded (TASK-34000.33).

    Args:
        data: The head ``_read_captured_output`` returned.
        size: The total number of bytes written; the rest is reported as
            dropped. Whitespace-only output with nothing dropped logs nothing.
    """
    from tldw_chatbook.Utils.log_sanitizer import redact_user_paths

    text = redact_user_paths(data.decode("utf-8", errors="replace")).rstrip()
    dropped = size - len(data)
    if not text and dropped <= 0:
        return
    if dropped > 0:
        text += f"\n[truncated {dropped} bytes]"
    logger.info(
        f"Output printed while loading a model (kept off the terminal):\n{text}"
    )


@contextmanager
def protect_file_descriptors(*, timeout: float = -1):
    """Context manager to protect file descriptors during subprocess operations.

    This fixes the "bad value(s) in fds_to_keep" error on macOS when the
    transformers library spawns subprocesses for model downloads.

    task-641 round 3: when ``sys.stdout``/``sys.stderr`` are non-fd-backed
    (e.g. Textual redirects BOTH to non-fd capture objects for the ENTIRE
    ``App.run()`` lifetime, on every thread -- see ``textual/app.py``'s
    ``with redirect_stdout(self._capture_stdout): with
    redirect_stderr(self._capture_stderr): await run_process_messages()``),
    the except-branch below used to do
    ``sys.stdout = os.fdopen(1, "w")`` / ``sys.stderr = os.fdopen(2, "w")``
    with ``os.fdopen``'s default ``closefd=True``. Those temporary wrapper
    objects OWNED the real, process-shared fd 1/2; the very next statement
    in the ``finally`` below (``sys.stdout = original_stdout``) dropped the
    only reference to them, CPython's refcounting GC finalized them
    synchronously right there, and their ``__del__``/``close()`` closed the
    shared fd 1/2 for the WHOLE PROCESS -- including whatever else (like
    Textual's own output ``WriterThread``, which writes to
    ``sys.__stderr__``, captured once at driver init and never
    re-resolved) still depended on that fd staying open. A single RAG
    Backfill worker thread loading a HuggingFace embedding model
    (``_HuggingFaceEmbedder``) through here was enough to silently kill
    Textual's ``WriterThread`` (an unguarded ``OSError`` on its next
    ``write()``) and permanently deadlock the main thread on its next
    (bounded, 30-slot) output-queue write -- a live re-UAT 100%-reproducible
    freeze traced via ``faulthandler`` all-threads dumps, confirmed
    empirically. ``closefd=False`` is the fix: a throwaway text wrapper
    around a fd it does not own must never be allowed to close that fd.

    task-641 round-3 review: the ``finally`` block must never close
    "whatever is currently in ``sys.stdout``/``sys.stderr``" -- if code
    inside the protected ``yield`` (e.g. a nested library call) reassigns
    ``sys.stdout``/``sys.stderr`` itself and leaves it there (for example
    ``sys.stdout = sys.__stdout__``), that would hand the SAME cleanup
    logic a REAL, fd-owning stream to close -- reopening the exact
    WriterThread-killing hazard through a different door. Only the wrapper
    objects THIS function itself creates (tracked via ``created_out``/
    ``created_err``, assigned once at creation and never re-read from
    ``sys.stdout``/``sys.stderr``) are ever closed here.

    TASK-34000.33 (L-33a): the non-fd case no longer binds the terminal's
    fd 1/2 at all. Textual owns those descriptors while the TUI runs, and a
    library's raw print through them was drawn over the screen (the
    review's "You are sending unauthenticated requests to the HF Hub"
    across the tab bar). Both names are bound to ONE private, fd-backed
    temporary file instead (``_open_capture_sink``): subprocess plumbing
    still gets a real descriptor. On exit the text is read back
    (``_read_captured_output``) before the sink -- which this process owns
    -- is closed, and sent to the log, capped at
    ``CAPTURED_OUTPUT_LOG_CAP_BYTES`` (``_log_captured_output``), only after
    every restore below has run: a logging failure is swallowed, so it can
    never skip a restore or mask the protected call's own exception.

    task-640 item 4: the entire body below runs under a module-level lock
    (see ``_fd_protection_lock`` above) so two threads can never interleave
    their save/reassign/restore sequences against the shared global state.
    """
    # Existing model-loading callers retain an unlimited wait. Interactive
    # session startup can opt into a bounded wait without changing global state
    # if another loader currently owns the guard.
    if not _fd_protection_lock.acquire(timeout=timeout):
        raise TimeoutError("fd_protection_busy")
    try:
        # Save original file descriptors
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        original_stdin = sys.stdin

        # Save original environment
        env_backup = os.environ.copy()

        # Save original subprocess.Popen to restore later
        original_popen = subprocess.Popen

        # Tracks ONLY the stream this function itself creates below -- never
        # read back from sys.stdout/sys.stderr at cleanup time (see
        # docstring). Both names hold the ONE private capture sink this
        # function owns (TASK-34000.33); it is closed exactly once.
        created_out = None
        created_err = None

        try:
            # Ensure we have real file descriptors, not wrapped objects
            # This is crucial for subprocess operations
            try:
                # Test if stdout/stderr are real files with valid file descriptors
                stdout_fd = sys.stdout.fileno()
                stderr_fd = sys.stderr.fileno()
                # Verify they're valid by attempting to use them
                os.fstat(stdout_fd)
                os.fstat(stderr_fd)
            except (AttributeError, ValueError, OSError):
                # stdout/stderr are wrapped/captured or invalid (Textual's
                # capture reports fileno() -1). TASK-34000.33 (L-33a): bind
                # them to a PRIVATE fd-backed sink, never the terminal's fd
                # 1/2 -- see the docstring. The finally below reads back what
                # was written, closes the sink this function owns, and logs
                # the text last.
                sink = _open_capture_sink()
                created_out = sink
                created_err = sink
                sys.stdout = sink
                sys.stderr = sink

            # Set environment to prevent subprocess issues
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

            # For macOS specifically
            if sys.platform == "darwin":
                os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
                # Ensure subprocess doesn't inherit bad file descriptors
                os.environ["PYTHONNOUSERSITE"] = "1"
                # Force subprocess to close all file descriptors except 0,1,2
                os.environ["PYTHON_SUBPROCESS_CLOSE_FDS"] = "1"

            yield

        finally:
            # Always restore the TRUE originals, regardless of what code inside
            # `yield` may have reassigned sys.stdout/sys.stderr to.
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            sys.stdin = original_stdin

            # TASK-34000.33: read what the protected call printed back here,
            # before the sink is closed below; it is logged only at the very
            # end, after every restore.
            captured = None
            if created_out is not None:
                captured = _read_captured_output(created_out)

            # Close ONLY the stream this function created -- NEVER whatever
            # currently sits in sys.stdout/sys.stderr (task-641 round-3 review;
            # see docstring). That is the one private capture sink
            # (TASK-34000.33), which this function owns; no fd 1/2 wrapper
            # exists any more.
            if created_out is not None:
                try:
                    created_out.close()
                except Exception:
                    pass
            if created_err is not None and created_err is not created_out:
                try:
                    created_err.close()
                except Exception:
                    pass

            # Restore original environment
            os.environ.clear()
            os.environ.update(env_backup)

            # Restore subprocess.Popen
            subprocess.Popen = original_popen

            # TASK-34000.33: log last, and never let a logging failure
            # replace the protected call's own exception.
            if captured is not None:
                try:
                    _log_captured_output(*captured)
                except Exception:
                    pass
    finally:
        _fd_protection_lock.release()
