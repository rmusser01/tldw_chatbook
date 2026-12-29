# Logging_Config.py
# Description: Configuration for logging
#
# Imports
import asyncio
import copy
import faulthandler
import functools
import logging
import os
import re
import signal
import sys
import threading
import traceback
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

#
# 3rd-Party Imports
from loguru import logger as loguru_logger
from textual._context import active_app  # loaded already by textual.logging
from textual.app import App
from textual.css.query import QueryError
from textual.logging import TextualHandler
from textual.widgets import RichLog

#
# Local Imports
from tldw_chatbook.config import get_cli_log_file_path, get_cli_setting
from tldw_chatbook.Utils.log_sanitizer import redact_log_line
from tldw_chatbook.Utils.private_paths import (
    PrivatePathError,
    lexical_path,
    open_private_binary,
    open_private_text_append_stream,
    secure_private_directory,
)
from tldw_chatbook.Utils.persistent_diagnostics import (
    PersistentDiagnosticFilter,
    persist_event,
)

if TYPE_CHECKING:
    from tldw_chatbook.app import TldwCli
#
########################################################################################################################
#
# Functions:


# --- Custom Logging Handler ---
class RichLogHandler(logging.Handler):
    def __init__(self, rich_log_widget: RichLog):
        super().__init__()
        self.rich_log_widget = rich_log_widget
        self.log_queue = asyncio.Queue()
        self.formatter = logging.Formatter(
            "{asctime} [{levelname:<8}] {name}:{lineno:<4} : {message}",
            style="{",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.setFormatter(self.formatter)
        self._queue_processor_task = None
        self._closed = False

    def start_processor(
        self, app: App
    ):  # Keep 'app' param for context if needed elsewhere, but don't use for run_task
        """Starts the log queue processing task using the widget's run_task."""
        if not self._queue_processor_task or self._queue_processor_task.done():
            try:
                # Get the currently running event loop
                loop = asyncio.get_running_loop()
                # Check if the loop is closed before creating task
                if loop.is_closed():
                    logging.warning(
                        "Cannot start RichLog processor: event loop is closed"
                    )
                    return

                # Create the task using the standard asyncio function
                self._queue_processor_task = loop.create_task(
                    self._process_log_queue(), name="RichLogProcessor"
                )
                logging.debug(
                    "RichLog queue processor task started via asyncio.create_task."
                )
            except RuntimeError as e:
                # Handle cases where the loop might not be running (shouldn't happen if called from on_mount)
                logging.error(f"Failed to get running loop to start log processor: {e}")
            except Exception as e:
                logging.error(f"Failed to start log processor task: {e}", exc_info=True)

    async def stop_processor(self):
        """Signals the queue processor task to stop and waits for it."""
        self._closed = True
        # This cancellation logic works for tasks created with asyncio.create_task
        if self._queue_processor_task and not self._queue_processor_task.done():
            logging.debug("Attempting to stop RichLog queue processor task...")
            self._queue_processor_task.cancel()
            try:
                # Wait for the task to acknowledge cancellation
                await self._queue_processor_task
            except asyncio.CancelledError:
                logging.debug("RichLog queue processor task cancelled successfully.")
            except Exception as e:
                # Log errors during cancellation itself
                logging.error(
                    f"Error occurred while awaiting cancelled log processor task: {e}",
                    exc_info=True,
                )
            finally:
                self._queue_processor_task = None  # Ensure it's cleared

    def close(self):
        """Close the handler and mark it as closed."""
        self._closed = True
        super().close()

    async def _process_log_queue(self):
        """Coroutine to process logs from the queue and write to the widget."""
        while True:
            try:
                message = await self.log_queue.get()
                if self.rich_log_widget.is_mounted and self.rich_log_widget.app:
                    self.rich_log_widget.write(message)
                self.log_queue.task_done()
            except asyncio.CancelledError:
                logging.debug("RichLog queue processor task received cancellation.")
                # Process any remaining items in the queue before exiting
                try:
                    while not self.log_queue.empty():
                        try:
                            message = self.log_queue.get_nowait()
                            if (
                                self.rich_log_widget.is_mounted
                                and self.rich_log_widget.app
                            ):
                                self.rich_log_widget.write(message)
                            self.log_queue.task_done()
                        except asyncio.QueueEmpty:
                            break
                except Exception:
                    pass  # Ignore errors during cleanup
                break  # Exit the loop on cancellation
            except RuntimeError as e:
                if "Event loop is closed" in str(e):
                    # Event loop was closed, exit gracefully
                    logging.debug("RichLog processor exiting due to closed event loop")
                    break
                else:
                    print(
                        f"!!! RUNTIME ERROR in RichLog processor: {e}", file=sys.stderr
                    )
                    traceback.print_exc(file=sys.stderr)
                    await asyncio.sleep(1)
            except Exception as e:
                print(f"!!! CRITICAL ERROR in RichLog processor: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                # Avoid continuous loop on error, maybe sleep?
                try:
                    await asyncio.sleep(1)
                except Exception:
                    # If we can't even sleep, the loop is probably closed
                    break

    def emit(self, record: logging.LogRecord):
        """Format the record and put it onto the async queue."""
        try:
            # Check if the processor task is still running
            if self._queue_processor_task and self._queue_processor_task.done():
                # Task is done, don't try to emit
                return

            message = self.format(record)
            # Use call_soon_threadsafe if emit might be called from non-asyncio threads (workers)
            # For workers started with thread=True, this is necessary.
            try:
                # Try to get the current event loop
                loop = asyncio.get_running_loop()
                # Check if the loop is closed before trying to use it
                if not loop.is_closed():
                    # Use call_soon_threadsafe to add to queue from any thread
                    loop.call_soon_threadsafe(self.log_queue.put_nowait, message)
                elif record.levelno >= logging.WARNING:
                    print(f"LOG_FALLBACK (loop closed): {message}", file=sys.stderr)
            except RuntimeError:
                # No event loop running, fallback to direct logging for warnings and above
                if record.levelno >= logging.WARNING:
                    print(f"LOG_FALLBACK: {message}", file=sys.stderr)
            except Exception as e:
                # Don't re-raise to avoid breaking the logging system
                if record.levelno >= logging.WARNING:
                    print(f"LOG_FALLBACK: {message} (Error: {e})", file=sys.stderr)
        except Exception:
            # Last resort - print to stderr to avoid losing critical messages
            print(
                "!!!!!!!! ERROR within RichLogHandler.emit !!!!!!!!!!", file=sys.stderr
            )
            traceback.print_exc(file=sys.stderr)


class PrivateRotatingFileHandler(RotatingFileHandler):
    """A rotating handler whose files stay inside the private-path boundary."""

    def __init__(
        self,
        filename: str | Path,
        mode: str = "a",
        maxBytes: int = 0,
        backupCount: int = 0,
        encoding: str | None = None,
        delay: bool = False,
        errors: str | None = None,
    ) -> None:
        selected = lexical_path(filename)
        self._maintenance_closed = False
        self._private_parent = selected.parent
        self._configured_backup_count = backupCount
        secure_private_directory(
            self._private_parent,
            create=True,
            application_owned=True,
        )
        self._harden_existing_generations(selected)
        super().__init__(
            selected,
            mode=mode,
            maxBytes=maxBytes,
            backupCount=backupCount,
            encoding=encoding,
            delay=delay,
            errors=errors,
        )
        try:
            self._harden_existing_generations(selected)
        except BaseException:
            self.close()
            raise

    def _generation_paths(self, active: Path) -> list[Path]:
        return [
            active,
            *(
                active.with_name(f"{active.name}.{index}")
                for index in range(1, self._configured_backup_count + 1)
            ),
        ]

    def _harden_existing_generations(self, active: Path | None = None) -> None:
        selected = active or lexical_path(self.baseFilename)
        for generation in self._generation_paths(selected):
            try:
                generation.lstat()
            except FileNotFoundError:
                continue
            with open_private_binary(generation):
                pass

    def _open(self):
        self._harden_existing_generations()
        return open_private_text_append_stream(
            self.baseFilename,
            application_owned_directory=self._private_parent,
            encoding=self.encoding or "utf-8",
            errors=self.errors,
        )

    def _maintenance_close_admission(self) -> None:
        """Flush and retire this file sink while other logger handlers stay live."""
        self.acquire()
        try:
            self._maintenance_closed = True
            if self.stream is not None:
                self.flush()
                self.stream.close()
                self.stream = None
        finally:
            self.release()

    def _maintenance_resume(self) -> None:
        """Reopen through private storage admission after capture releases it."""
        self.acquire()
        try:
            if self._closed:
                raise RuntimeError("logging_handler_closed")
            if not self._maintenance_closed:
                return
            if self.stream is not None:
                raise RuntimeError("logging_pause_incomplete")
            self.stream = self._open()
            self._maintenance_closed = False
        finally:
            self.release()

    def emit(self, record: logging.LogRecord) -> None:
        """Keep paused diagnostic output on the logger's other installed sinks."""
        if not self._maintenance_closed:
            super().emit(record)

    def doRollover(self) -> None:
        """Rotate only after every existing generation passes private checks."""

        self._harden_existing_generations()
        super().doRollover()
        self._harden_existing_generations()


class RedactingFileFormatter(logging.Formatter):
    """Formatter that masks recognized credentials and PII in every record.

    TASK-23190. Redaction here is a property of the *sink*, not of the caller:
    a record is sanitized on the way to disk whoever logged it and whether or
    not that code opted in. The standing rule from the loguru ``diagnose``
    incident is to fix disclosure at the sink rather than at each call site,
    and TASK-23108 leans on exactly that by telling users "Details are in Logs
    (F3)" while its own user-facing paths log only exception type names.

    Applied at the format step rather than as a ``logging.Filter`` for two
    reasons:

    * A filter would have to rewrite ``record.msg``/``record.args``, and the
      record object is shared with every other handler on the logger. Mutating
      it changes what the terminal and the in-app Logs screen see, and does so
      from whichever thread emitted the record.
    * Only the formatted string contains the exception traceback and stack
      info. A filter that scrubbed ``record.msg`` would leave a credential
      embedded in ``str(exc)`` -- the exact shape TASK-23108 was filed about --
      untouched in the ``exc_info`` block appended after it.

    ``redact_log_line`` is reused verbatim, and this formatter is also the
    in-app Logs buffer's (``LogsBufferHandler``), so file and clipboard
    diagnostics share the same policy. Its ``MAX_REDACTED_LINE_CHARS`` cap is
    kept rather than disabled: the cap cuts on a token boundary before
    redaction, preserving credential detection while bounding sanitizer work.
    A record body longer than 2,000 characters is truncated on disk as well as
    in the Logs screen.

    PERF-03 (TASK-33262): what is redacted is the record's *body* -- message,
    exception text and stack, everything a caller controls -- and it is
    redacted once per record (``_redacted_body``). Each sink then lays its own
    prefix of code-side metadata (timestamp, level, logger name, line number)
    around that one result. Redacting each sink's whole line instead cost three
    sanitizer passes per INFO record: ``RotatingFileHandler.shouldRollover``
    formats the record before ``emit`` formats it again, and the Logs buffer
    uses a different layout.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Return formatted diagnostics with recognized credentials/PII masked.

        Args:
            record: Log record whose message, exception and stack information
                are formatted before redaction.

        Returns:
            Formatted sink text with recognized credentials and PII masked,
            subject to the sanitizer's token-aligned length limit.

        Raises:
            KeyError: If message interpolation references a missing argument key.
            TypeError: If message arguments or record values cannot be formatted.
            ValueError: If a format specifier is invalid or a required formatter
                field is absent from the record.
        """

        # `message` is the last field of both sink layouts, so the body -- with
        # its traceback -- lands exactly where Formatter.format would put it.
        record.message = _redacted_body(record)
        safe_name = _safe_logger_name(record.name)
        if safe_name != record.name:
            # Rare: a logger name carrying a secret or a line break. Lay the
            # line out from a copy so other handlers keep the original record.
            record = copy.copy(record)
            record.name = safe_name
        if self.usesTime():
            record.asctime = self.formatTime(record, self.datefmt)
        return self.formatMessage(record)


#: Renders a record's caller-controlled text: message, then exception and stack.
_BODY_FORMATTER = logging.Formatter()
_REDACTED_BODY_ATTR = "_tldw_redacted_body"


def _redacted_body(record: logging.LogRecord) -> str:
    """Return the record's redacted body, running the sanitizer at most once."""
    body = record.__dict__.get(_REDACTED_BODY_ATTR)
    if body is None:
        body = redact_log_line(_BODY_FORMATTER.format(record))
        setattr(record, _REDACTED_BODY_ATTR, body)
    return body


@functools.lru_cache(maxsize=512)
def _safe_logger_name(name: str) -> str:
    """Return ``name`` redacted and on one line, as both sink layouts print it.

    The whole-line redaction this replaced covered the logger name too; names
    are few, so each is sanitized once.
    """
    return redact_log_line(name).replace("\r", " ").replace("\n", " ")


def _private_file_formatter() -> logging.Formatter:
    """Return the redacting formatter used by the private file sink."""

    return RedactingFileFormatter(
        "%(asctime)s [%(levelname)-8s] %(name)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class LogsBufferHandler(logging.Handler):
    """Feed the in-app Logs screen and its bounded "Copy all" buffer.

    Both the live view and Copy all get the same credential/PII-redacted line
    as the private file, from the same single redaction pass. The bounded
    buffers are appended at emit time, from any thread (``deque.append`` is
    thread-safe), so Copy all never misses a record. Only the widget update
    is handed to the app loop when a record arrives from another thread.
    """

    def __init__(self, app: "TldwCli", *, buffer: Any = None) -> None:
        """Feed ``app``'s Logs buffers and its current Logs window.

        Args:
            app: The running app; owns ``_log_buffer``, ``_log_records`` and
                ``_current_logs_window``. Gains ``_log_records_lock`` and
                ``_log_records_seq``, which the Logs window reads when it seeds
                from the buffer.
            buffer: Optional pre-built :class:`LogsSessionBuffer` to share.
        """
        super().__init__()
        from tldw_chatbook.Utils.logs_service import LogsSessionBuffer

        self.app = app
        self.setFormatter(
            RedactingFileFormatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
        )
        self._loop = _running_loop()
        # A worker record is buffered at once but displayed later on the loop.
        # Numbering each buffered record under a lock the Logs window also
        # seeds under lets the deferred display skip a record the window
        # already loaded from the buffer (Qodo, #2904).
        buf = buffer
        if not isinstance(buf, LogsSessionBuffer):
            try:
                existing = app._logs_session_buffer
            except AttributeError:
                existing = None
            buf = existing if isinstance(existing, LogsSessionBuffer) else None
        if buf is None:
            try:
                existing_records = app._log_records
            except AttributeError:
                existing_records = None
            try:
                existing_lines = app._log_buffer
            except AttributeError:
                existing_lines = None
            buf = LogsSessionBuffer(
                records=existing_records,
                lines=existing_lines,
            )
            app._logs_session_buffer = buf
        self._buffer = buf
        self._sequence = buf.sequence
        self._record_listeners: list[Callable[[str, str, str, int], None]] = []
        app._log_buffer = buf.lines
        app._log_records = buf.records
        app._log_records_lock = buf.lock
        app._log_records_seq = buf.sequence

    def add_record_listener(
        self, listener: Callable[[str, str, str, int], None]
    ) -> None:
        """Register a callback ``(level, name, message, sequence)`` under the buffer lock."""
        with self.app._log_records_lock:
            if listener not in self._record_listeners:
                self._record_listeners.append(listener)

    def remove_record_listener(
        self, listener: Callable[[str, str, str, int], None]
    ) -> None:
        """Unregister a previously registered record listener under the buffer lock."""
        with self.app._log_records_lock:
            if listener in self._record_listeners:
                self._record_listeners.remove(listener)

    def snapshot_report_tail(
        self, limit: int = 500
    ) -> tuple[int, int, tuple[tuple[str, str, str], ...]]:
        """Return the sequence watermark, buffer size, and immutable sanitized tail."""
        return self._buffer.snapshot_report_tail(limit=limit)

    def snapshot_records(self) -> tuple[int, tuple[tuple[str, str, str], ...]]:
        """Return ``(sequence, records)`` atomically under the handler lock."""
        return self._buffer.snapshot_records()

    def snapshot_all_lines(self) -> tuple[str, ...]:
        """Return all buffered redacted log lines atomically under the handler lock."""
        return self._buffer.snapshot_all_lines()

    def emit(self, record: logging.LogRecord) -> None:
        """Append the redacted line to the buffers, then show it in the Logs view.

        Args:
            record: Record to format, store and display.
        """
        try:
            message = self.format(record)
            name = _safe_logger_name(record.name)
            app = self.app
            with self._buffer.lock:
                sequence = self._buffer.append_unlocked(
                    record.levelname, name, message
                )
                self._sequence = sequence
                app._log_records_seq = sequence
            loop = self._loop
            if loop is None or _running_loop() is loop:
                self._display(record.levelname, name, message, sequence)
            elif not loop.is_closed():  # else nothing is left to display it
                loop.call_soon_threadsafe(
                    self._display, record.levelname, name, message, sequence
                )
        except Exception:
            self.handleError(record)

    def _display(self, level: str, name: str, message: str, sequence: int) -> None:
        app = self.app
        with app._log_records_lock:
            listeners = tuple(self._record_listeners)
        for listener in listeners:
            try:
                listener(level, name, message, sequence)
            except Exception:
                pass

        # Preferred live path: the Logs screen's LogsWindow applies the user's
        # active filters as records arrive.
        logs_window = getattr(app, "_current_logs_window", None)
        if logs_window is not None:
            if sequence <= getattr(logs_window, "_seeded_through", 0):
                return  # loaded from the buffer when the window seeded
            try:
                logs_window.append_record(level, name, message)
                return
            except Exception:
                pass  # Widget might not be mounted

        # Legacy fallback: write straight to the RichLog widget.
        widget = getattr(app, "_current_log_widget", None)
        if widget:
            try:
                widget.write(message)
            except Exception:
                pass  # Widget might not be mounted


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _configure_private_file_logging(root_logger: logging.Logger) -> bool:
    """Install the private file sink, leaving existing handlers on failure."""

    try:
        log_file_path = get_cli_log_file_path()
        existing_handler = next(
            (
                handler
                for handler in root_logger.handlers
                if isinstance(handler, PrivateRotatingFileHandler)
                and handler.baseFilename == str(log_file_path)
            ),
            None,
        )
        if existing_handler is not None:
            # Reconcile handlers installed under the former metadata-only
            # policy; the formatter masks credentials and PII in log text.
            for item in tuple(existing_handler.filters):
                if isinstance(item, PersistentDiagnosticFilter):
                    existing_handler.removeFilter(item)
            # TASK-23190. Reconciled for the same reason the filter above is:
            # a handler installed by an earlier revision (or by any other
            # caller that built one) would otherwise keep writing unredacted
            # lines for the rest of the process.
            if not isinstance(existing_handler.formatter, RedactingFileFormatter):
                existing_handler.setFormatter(_private_file_formatter())
            root_logger.info("Private rotating file logging is already installed.")
            # TASK-1240 (M8). This path returns True exactly like the install
            # path below, so it has to emit exactly like it too. An earlier
            # revision returned here directly, which let a caller be told the
            # sink is live while the log stayed empty -- the one state this
            # design instructs a maintainer to read as "the sink did not
            # install".
        else:
            max_bytes = int(get_cli_setting("logging", "log_max_bytes", 10485760))
            backup_count = int(get_cli_setting("logging", "log_backup_count", 5))
            file_log_level_name = str(
                get_cli_setting("logging", "file_log_level", "INFO")
            ).upper()
            file_log_level = getattr(logging, file_log_level_name, logging.INFO)
            file_handler = PrivateRotatingFileHandler(
                log_file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(file_log_level)
            file_handler.setFormatter(_private_file_formatter())
            root_logger.addHandler(file_handler)
            root_logger.info(
                "Private rotating file logging installed at level %s.",
                logging.getLevelName(file_log_level),
            )
    except PrivatePathError as exc:
        root_logger.warning(
            "File logging disabled: unsafe persistent target (%s).",
            exc.result.status.value,
        )
        return False
    except Exception as exc:
        root_logger.warning(
            "File logging disabled: persistent sink setup failed (%s).",
            type(exc).__name__,
        )
        return False

    # TASK-1240. Written the moment the sink is live, so at the *default*
    # `file_log_level` an empty file means "the sink did not install" rather
    # than "nothing has happened yet". This function swallows install failures
    # (it warns and returns False), so without this line those two states are
    # indistinguishable.
    #
    # That reading is scoped to the default. Under a raised `file_log_level`,
    # or a raised `general.log_level` (root still sits at that value here --
    # `configure_application_logging` lowers root to match the most verbose
    # handler only *after* calling this function), this INFO record is filtered
    # like any other. An empty log there means "configured to be quiet", not
    # "failed".
    #
    # Severity is deliberately NOT inflated to force the line past those gates.
    # An earlier revision emitted at max(handler level, root level), which made
    # a *successful install* render as WARNING or CRITICAL. These records
    # propagate to every root handler -- the terminal and the in-app Logs
    # screen included -- so a normal startup would read as a critical event and
    # could trip alerting integrations. Severity is semantic; it is not a
    # transport for defeating a level gate. INFO is the honest severity for a
    # success, and a configuration that filters it is working as asked.
    #
    # Emitted OUTSIDE the try above (M7): that try's handlers report "install
    # failed" and return False, so a future failure originating in this call --
    # after the handler is built, filtered and attached -- would misreport a
    # working sink as a broken one.
    try:
        persist_event(
            "logging",
            "persistent_sink_installed",
            level=logging.INFO,
            status="ok",
        )
    except Exception:
        # Diagnostics must never be the reason the sink reports failure.
        pass
    return True


#: The loguru record each thread forwarded last; see _forward_loguru_to_standard.
_forwarded = threading.local()


def _forward_loguru_to_standard(message) -> None:
    """Forward a Loguru record while preserving its original ownership.

    The source path is attached for the persistent handler's admission filter.
    Non-persistent handlers continue to receive the original message and
    exception details.
    """

    record = message.record
    # While sync_loguru_forward_level swaps sinks, the old and new forwarder
    # both receive one log call's record dict; forward it once. Keyed by id
    # plus timestamp so no reference to the record (or its traceback) is kept.
    key = (id(record), record["time"])
    if getattr(_forwarded, "key", None) == key:
        return
    _forwarded.key = key
    level_mapping = {
        "TRACE": logging.DEBUG,
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "SUCCESS": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    std_level = level_mapping.get(record["level"].name, logging.INFO)
    std_logger = logging.getLogger(record["name"])
    extra = {"_tldw_source_path": str(record["file"].path)}
    text = _with_bound_exception_type(record)
    if record["exception"]:
        std_logger.log(
            std_level,
            text,
            exc_info=record["exception"],
            extra=extra,
        )
    else:
        std_logger.log(std_level, text, extra=extra)


#: A bound ``exception_type`` is rendered only when it is a plain class name.
_BOUND_EXCEPTION_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


def _with_bound_exception_type(record) -> str:
    """Return the message, plus a bound ``exception_type`` when one is present.

    TASK-38989: bounded logs (Persona Buddy, its preferences) keep a fixed
    category message and bind the failure class instead of interpolating it.
    This forwarder is the only production loguru sink and passes on only the
    message, so the class must be appended here or users never see it. Only
    that one reviewed key is rendered, and only as a plain class name; no
    other ``extra`` field reaches the log. The persistent sink's formatter
    still redacts the whole line.
    """
    exception_type = record["extra"].get("exception_type")
    if isinstance(exception_type, str) and _BOUND_EXCEPTION_TYPE.fullmatch(
        exception_type
    ):
        return f"{record['message']}: {exception_type}"
    return record["message"]


#: (loguru sink id, level) of the forwarder ``configure_application_logging``
#: installed, so ``sync_loguru_forward_level`` re-levels exactly that sink.
_loguru_forward_sink: tuple[int, int] | None = None
_LOGURU_FORWARD_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}"
)


def _loguru_forward_level() -> int:
    """Return the lowest loguru level a forwarded record could still pass at.

    PERF-03 (TASK-33262). The forwarder used to sit at TRACE, so loguru's
    early level check never fired: every dropped ``logger.debug`` still built
    a record (~7-8 us instead of ~0.15 us), every ``opt(lazy=True)`` argument
    was evaluated, and a dropped ``opt(exception=True).debug`` formatted a
    traceback. Forwarded records land on ``logging.getLogger(<module>)``, so
    what decides is the effective level of the root and ``tldw_chatbook``
    loggers. TRACE is forwarded as DEBUG, so a DEBUG threshold keeps TRACE.
    """
    threshold = min(
        logging.getLogger().getEffectiveLevel(),
        logging.getLogger("tldw_chatbook").getEffectiveLevel(),
    )
    return 0 if threshold <= logging.DEBUG else threshold


def sync_loguru_forward_level() -> None:
    """Re-level the loguru->stdlib forwarder after a stdlib level change.

    loguru cannot change a sink's level in place, so the forwarder is replaced:
    the new sink is added before the old one goes, so no record falls between
    them, and a record both see is forwarded once. A forwarder that someone
    else removed stays removed.
    """
    global _loguru_forward_sink
    if _loguru_forward_sink is None:
        return
    old_id, old_level = _loguru_forward_sink
    level = _loguru_forward_level()
    if level == old_level:
        return
    new_id = loguru_logger.add(
        _forward_loguru_to_standard,
        format=_LOGURU_FORWARD_FORMAT,
        level=level,
        diagnose=False,  # task-2119: see configure_application_logging.
        backtrace=True,
    )
    try:
        loguru_logger.remove(old_id)
    except ValueError:
        loguru_logger.remove(new_id)
        _loguru_forward_sink = None
        return
    _loguru_forward_sink = (new_id, level)


#: Where faulthandler writes. Sits beside the private application log, and is
#: treated with the same care: a dump contains live stack frames.
CRASH_DUMP_FILENAME = "faulthandler.log"

#: Dumps append, so an unattended process that keeps hitting the same fault
#: could grow the file without bound. Reset at startup once past this ceiling.
#: ponytail: truncate-at-startup, not real rotation -- a single oversized file
#: is the only failure mode, and one previous crash is what anyone actually
#: reads. Move to a generation scheme only if that proves insufficient.
CRASH_DUMP_MAX_BYTES = 1_048_576

#: Held open for the process lifetime: faulthandler writes to this descriptor
#: from a signal/fault context, so it cannot be reopened lazily.
_crash_dump_stream = None


def enable_crash_forensics():
    """Install faulthandler so a segfault or deadlock leaves evidence.

    Writes to the private log directory rather than stderr, because a TUI owns
    the screen and a dump printed there is lost with the alternate buffer. All
    threads are included so a deadlock -- not just a crash -- is diagnosable,
    and ``SIGUSR2`` dumps on demand from a process that is still hung.

    Never raises: this is a diagnostic aid, and failing to install it must not
    become a boot failure.

    Returns:
        The dump file path, or None when forensics could not be installed.
    """
    global _crash_dump_stream

    if _crash_dump_stream is not None:
        # `configure_application_logging` runs twice in a normal boot; the
        # first install is the one that counts.
        return None

    stream = None
    try:
        log_directory = lexical_path(get_cli_log_file_path()).parent
        secure_private_directory(log_directory, create=True, application_owned=True)
        dump_path = log_directory / CRASH_DUMP_FILENAME

        descriptor = os.open(
            dump_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        stream = os.fdopen(descriptor, "ab", buffering=0)

        # Bound the file through the descriptor we just opened, not by path.
        # `os.truncate(path, 0)` follows symlinks, so a link planted at
        # faulthandler.log would have had its TARGET truncated before the
        # O_NOFOLLOW open refused it.
        if os.fstat(stream.fileno()).st_size > CRASH_DUMP_MAX_BYTES:
            os.ftruncate(stream.fileno(), 0)

        faulthandler.enable(file=stream, all_threads=True)

        # On-demand dump from a wedged process. Absent on Windows.
        on_demand_signal = getattr(signal, "SIGUSR2", None)
        if on_demand_signal is not None and hasattr(faulthandler, "register"):
            try:
                faulthandler.register(
                    on_demand_signal, file=stream, all_threads=True, chain=False
                )
            except (OSError, RuntimeError, ValueError):
                # Some embeddings disallow handler registration; the crash
                # dump above is the part that matters.
                pass

        # Keep a reference so the descriptor outlives this frame.
        _crash_dump_stream = stream
        return dump_path
    except Exception as exc:  # noqa: BLE001 -- must never break startup
        if stream is not None:
            # Otherwise the descriptor leaks on every failed attempt.
            try:
                stream.close()
            except OSError:
                pass
        # Swallowing silently would make a misconfiguration invisible -- this
        # branch hid a TypeError during development. Report the class only; the
        # message could carry a path.
        logging.debug(
            "Crash forensics unavailable (exception_type=%s).", type(exc).__name__
        )
        return None


#: Set by ``mark_console_as_server``: this process serves, and an operator,
#: not a TUI, watches its terminal (TASK-34100.44 code review item 4).
_server_console = False


def mark_console_as_server() -> None:
    """Record that this process serves, so no TUI will draw on its terminal.

    TASK-34100.44 code review item 4. Both ``--serve`` branches in
    app_entry.py call it before the server starts. A server's operator
    expects its errors on the console whatever thread raised them, so a
    worker-thread record at ERROR or above prints there; lower levels keep
    the no-TUI rule (the log when the file sink writes them). One-way: a
    server process never starts a TUI.
    """
    global _server_console
    _server_console = True


class WorkerQuietTextualHandler(TextualHandler):
    """The root console handler, minus the worker-thread terminal echo.

    TASK-34100.44. Textual's ``TextualHandler.emit`` hands a record to the
    active app's devtools log, and when the emitting context has no active
    app it *prints* the record to ``sys.stderr``. A Textual thread worker
    (its executor does not copy the context) and any raw thread never have
    an active app, so their records always took the print branch. While the
    TUI runs, two windows point ``sys.stderr`` at the terminal:
    ``protect_file_descriptors()`` rebinds it to fd 2 around the
    embedding-model load, and the ingest parse pool is built under
    ``redirect_stderr(sys.__stderr__)``. A huggingface_hub WARNING raised in
    the first window was drawn over the tab bar during a first Library
    import. The same holds on the main thread for a coroutine or callback
    that a worker hands to the UI loop with ``run_coroutine_threadsafe`` or
    ``call_soon_threadsafe`` rather than ``app.call_from_thread``: it runs in
    the worker's copied context, which has no active app either.

    Such a record is dropped here, and only here: the private log file and
    the Logs screen buffer are separate root handlers and still receive it.
    It no longer reaches the ``textual console`` devtools log, which only
    ever got it as a captured print. With an active app, a record still goes
    to ``app.log``. ``_drop_terminal_echo`` holds the rule. While a TUI is
    drawing (the registered app is still running), no record without an
    active app prints. Outside that, the main thread prints as Textual always
    did: before ``app.run()`` and after the TUI leaves the screen (capped at
    WARNING under quiet startup, TASK-21147), and inside a loop no app owns,
    such as ``tldw-cli --serve``'s server loop (review round r2). A
    worker-thread record with no TUI prints in three cases, checked in this
    order: under ``TLDW_VERBOSE_STARTUP=1``; at ERROR or above in a server
    process (``mark_console_as_server``); and when no private file sink will
    write it (none installed, its level or filters reject the record, or
    storage maintenance holds it closed). Otherwise it goes to the log only,
    the direction TASK-34100.13 took for pre-TUI notices.
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Hand ``record`` to Textual unless Textual would print it mid-TUI.

        Args:
            record: The record the root logger dispatched.
        """
        if active_app.get(None) is None and _drop_terminal_echo(record):
            return
        super().emit(record)


def _drop_terminal_echo(record: logging.LogRecord) -> bool:
    """Whether to drop the print of a record that has no active app.

    Dropped wherever the print could land on a TUI that is drawing, that is,
    while the registered app's message loop runs
    (``Utils/app_shutdown.registered_app_is_running``; ``TldwCli.on_mount``
    registers): on the main thread inside that app's loop, where a coroutine
    or callback a worker hands over runs with no active app, and on any
    worker or raw thread. Textual leaves application mode before it runs
    ``on_unmount``, so the app's own unmount is not a TUI that is drawing.
    With no TUI, a worker-thread record prints in three cases, in this
    order: under ``TLDW_VERBOSE_STARTUP=1``; at ERROR or above in a server
    process (``mark_console_as_server``); and when no private file sink will
    write it (none installed, its level or filters reject the record, or
    storage maintenance holds it closed), because the terminal is then its
    only sink. Otherwise it goes to the log only. Elsewhere on the main
    thread -- before ``app.run()``, after the TUI has left the screen, or
    inside a loop no app owns, such as ``tldw-cli --serve``'s aiohttp server
    loop -- Textual prints, as it always did.

    Args:
        record: The record the root logger dispatched.

    Returns:
        Whether to drop the record's terminal echo.
    """
    on_main_thread = threading.current_thread() is threading.main_thread()
    if on_main_thread:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
    # Avoid acquiring Python's import lock inside logging.Handler.emit()
    # (AB-BA deadlock with imports that log) and keep no new boot import
    # (ADR-097): if app_shutdown has not been imported yet, no app is running.
    app_shutdown_mod = sys.modules.get("tldw_chatbook.Utils.app_shutdown")
    if app_shutdown_mod is not None:
        tui_drawing, app_loop = app_shutdown_mod.running_app_state()
    else:
        tui_drawing, app_loop = False, None
    if on_main_thread:
        return tui_drawing and loop is app_loop
    if tui_drawing:
        return True
    startup_mod = sys.modules.get("tldw_chatbook.Utils.startup_logging")
    is_quiet = (
        startup_mod.startup_stderr_is_quiet()
        if startup_mod is not None
        else not os.environ.get("TLDW_VERBOSE_STARTUP", "").strip()
    )
    if not is_quiet:
        return False  # TLDW_VERBOSE_STARTUP=1 shows everything (TASK-21147)
    if _server_console and record.levelno >= logging.ERROR:
        return False  # a server's operator watches this terminal
    return _private_file_sink_writes(record)


def _private_file_sink_writes(record: logging.LogRecord) -> bool:
    """Whether a private file sink on the root logger will write ``record``.

    Level-aware: a sink set to ``[logging] file_log_level = "ERROR"`` does
    not write a WARNING. A sink storage maintenance holds closed
    (``_maintenance_closed``, Backup_Recovery/runtime_maintenance.py) writes
    nothing and counts as absent.

    Args:
        record: The record the root logger dispatched.

    Returns:
        True when some installed sink admits the record.
    """
    for handler in tuple(logging.getLogger().handlers):
        if (
            isinstance(handler, PrivateRotatingFileHandler)
            and not handler._maintenance_closed
            and record.levelno >= handler.level
            and (not handler.filters or handler.filter(record))
        ):
            return True
    return False


def configure_application_logging(app_instance):
    """Sets up all logging handlers, including Loguru integration."""
    global _loguru_forward_sink
    # FIXME - LOGGING MAY BRING BACK BLINKING
    temp_handler = logging.StreamHandler(sys.stdout)
    temp_handler.setLevel(logging.DEBUG)
    logging.getLogger().addHandler(temp_handler)
    # This first logging.info will go to the stderr handler from the initial basicConfig
    logging.info("--- _setup_logging START (from Logging_Config.py) ---")
    # Install before the rest of setup: a crash during logging configuration is
    # exactly the sort this is meant to catch (TASK-26037).
    enable_crash_forensics()
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # --- BEGIN LOGURU MANAGEMENT (Your existing code is mostly fine here) ---
    try:
        loguru_logger.remove()  # Good: removes Loguru's default stderr sink
        _loguru_forward_sink = None
        logging.info("Loguru: All pre-existing sinks removed.")

        # PERF-03: at the stdlib threshold, not TRACE (see
        # `_loguru_forward_level`); re-levelled by `sync_loguru_forward_level`.
        forward_level = _loguru_forward_level()
        forward_sink_id = loguru_logger.add(
            _forward_loguru_to_standard,
            format=_LOGURU_FORWARD_FORMAT,
            level=forward_level,
            # task-2119 (security): diagnose=False is load-bearing, not
            # cosmetic. With it left at loguru's default (True), any
            # exception logged via `logger.opt(exception=True)` -- e.g. the
            # provider request handlers in LLM_Calls/LLM_API_Calls.py, which
            # hold the raw Authorization/x-api-key header and the resolved
            # API key as frame locals -- has those locals dumped alongside
            # the traceback. `_forward_loguru_to_standard` itself only reads
            # `record["exception"]` (safe against stdlib's own, locals-free
            # formatter), but loguru builds the diagnose-formatted text for
            # *every* sink on this record regardless of what the sink does
            # with it, so leaving this sink diagnose=True still means a
            # secret-bearing string gets materialized on each such call.
            # backtrace stays True: the exception type, message, and full
            # stack of *source lines* are still logged -- only the per-frame
            # local-variable dump is suppressed.
            diagnose=False,
            backtrace=True,
        )
        _loguru_forward_sink = (forward_sink_id, forward_level)
        # This log message will also currently go to the initial basicConfig stderr handler
        logging.info(
            "Loguru: Configured to forward its messages to standard Python logging system."
        )
    except Exception as e:
        # This log message will also currently go to the initial basicConfig stderr handler
        logging.error(
            f"Loguru: Error during Loguru reconfiguration: {e}", exc_info=True
        )
    # --- END LOGURU MANAGEMENT ---

    # --- CONFIGURE STANDARD PYTHON LOGGING ROOT LOGGER ---
    root_logger = logging.getLogger()

    # !!! IMPORTANT FIX: Remove all existing handlers from the root logger !!!
    # This will get rid of the StreamHandler (to stderr) added by the initial
    # global logging.basicConfig() call.
    initial_handlers_removed_count = 0
    for handler in root_logger.handlers[:]:  # Iterate over a copy
        root_logger.removeHandler(handler)
        if hasattr(handler, "close") and callable(handler.close):
            try:
                handler.close()
            except Exception:
                pass  # Ignore errors during close of old handlers
        initial_handlers_removed_count += 1

    # Log this removal using Loguru, as standard logging has no handlers yet.
    # This message will go to Loguru's sink (which forwards to std logging,
    # but std logging has no handlers yet, so it might hit Python's "last resort" stderr).
    # Or, better, print to stderr just for this one-off setup message if needed, then rely on proper handlers.
    from tldw_chatbook.Utils.startup_logging import startup_stderr_is_quiet

    quiet_startup = startup_stderr_is_quiet()
    if initial_handlers_removed_count > 0 and not quiet_startup:
        # Using print here because logging state is actively being changed.
        # This should be one of the last messages to hit raw stderr if setup is correct.
        print(
            f"INFO: _setup_logging: Removed {initial_handlers_removed_count} pre-existing handler(s) from root logger.",
            file=sys.stderr,
        )

    # Now that root_logger is clean, set its overall level.
    # This level acts as a filter before messages reach any of its handlers.
    initial_log_level_str = (
        app_instance.app_config.get("general", {}).get("log_level", "INFO").upper()
    )
    initial_log_level = getattr(logging, initial_log_level_str, logging.INFO)
    root_logger.setLevel(initial_log_level)
    sync_loguru_forward_level()
    # (A temporary print to confirm, as logging to root_logger now might go to "last resort" until a handler is added)
    if not quiet_startup:
        print(
            f"INFO: _setup_logging: Root logger level set to {logging.getLevelName(root_logger.level)}",
            file=sys.stderr,
        )

    # --- Add TextualHandler (to standard logging) ---
    # (Your existing TextualHandler setup code is fine)
    # Ensure it's added AFTER clearing old handlers and setting root level.
    # ...
    has_textual_handler = any(
        isinstance(h, TextualHandler) for h in root_logger.handlers
    )
    if not has_textual_handler:
        # TASK-34100.44: never echoes a worker thread's record to the terminal.
        textual_console_handler = WorkerQuietTextualHandler()
        # TASK-21147 (UAT G-7): pre-mount, TextualHandler falls back to
        # printing on stderr — the cold-start "wall of INFO" (DB migrations
        # etc.) a first-time user sees before the TUI takes over. Under the
        # default quiet startup it is capped at WARNING; the file and
        # RichLog handlers keep the configured level, and
        # TLDW_VERBOSE_STARTUP=1 restores the historical behavior.
        textual_console_handler.setLevel(
            max(initial_log_level, logging.WARNING)
            if quiet_startup
            else initial_log_level
        )
        console_formatter = logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        textual_console_handler.setFormatter(console_formatter)
        root_logger.addHandler(textual_console_handler)
        # Now, logging.info should go to Textual's dev console (and other handlers added below)
        logging.info(
            f"Standard Logging: Added TextualHandler (Level: {logging.getLevelName(textual_console_handler.level)})."
        )
    else:
        logging.info("Standard Logging: TextualHandler already exists.")

    # Test Loguru message again. It should now go to TextualHandler (and others).
    loguru_logger.info(
        "Loguru Test: This message from Loguru should now appear in Textual dev console (and other configured handlers)."
    )

    # --- Setup RichLog Handler (to standard logging) ---
    # (Your existing RichLogHandler setup code is fine, ensure it's added AFTER clearing)
    # ...
    try:
        log_display_widget = app_instance.query_one("#app-log-display", RichLog)
        # Check if it's already added by a previous call (should not happen if _setup_logging is called once)
        if not any(
            isinstance(h, RichLogHandler) and h.rich_log_widget is log_display_widget
            for h in root_logger.handlers
        ):
            if not app_instance._rich_log_handler:  # Create if it doesn't exist
                app_instance._rich_log_handler = RichLogHandler(log_display_widget)
            # Configure and add
            rich_log_handler_level_str = (
                app_instance.app_config.get("logging", {})
                .get("rich_log_level", "DEBUG")
                .upper()
            )
            rich_log_handler_level = getattr(
                logging, rich_log_handler_level_str, logging.DEBUG
            )
            app_instance._rich_log_handler.setLevel(rich_log_handler_level)
            root_logger.addHandler(app_instance._rich_log_handler)
            logging.info(
                f"Standard Logging: Added RichLogHandler (Level: {logging.getLevelName(app_instance._rich_log_handler.level)})."
            )
        else:
            logging.info(
                "Standard Logging: RichLogHandler already exists and is added."
            )
    except QueryError:
        # The legacy Logs window widget (#app-log-display) does not exist in the
        # master-shell UI, so skipping the RichLogHandler here is expected on every boot.
        logging.debug(
            "RichLogHandler setup skipped: #app-log-display widget not present (legacy Logs window)."
        )
        app_instance._rich_log_handler = None
    except Exception as e:
        logging.error(f"!!! ERROR setting up RichLogHandler: {e}", exc_info=True)
        app_instance._rich_log_handler = None

    # File logging is isolated so an unsafe target cannot remove terminal/UI sinks.
    _configure_private_file_logging(root_logger)

    # Re-evaluate lowest level for standard logging root logger
    # (Your existing logic for this is fine)
    all_std_handlers = root_logger.handlers
    if all_std_handlers:
        handler_levels = [h.level for h in all_std_handlers if h.level > 0]
        if handler_levels:
            lowest_effective_level = min(handler_levels)
            current_root_level = root_logger.level
            # Only adjust root logger level if it's currently *less* verbose (higher numeric value)
            # than the most verbose handler.
            if current_root_level > lowest_effective_level:
                logging.info(
                    f"Standard Logging: Adjusting root logger level from {logging.getLevelName(current_root_level)} to {logging.getLevelName(lowest_effective_level)} to match most verbose handler."
                )
                root_logger.setLevel(lowest_effective_level)
        logging.info(
            f"Standard Logging: Final Root logger level is: {logging.getLevelName(root_logger.level)}"
        )
    else:
        logging.warning(
            "Standard Logging: No handlers found on root logger after setup!"
        )

    sync_loguru_forward_level()
    # TASK-34100.13: warnings held off the pre-TUI terminal go to the log now.
    from tldw_chatbook.Utils.startup_logging import replay_startup_notices

    replay_startup_notices()
    logging.info("Logging setup complete.")
    logging.info("--- _setup_logging END ---")


#
# End of Logging_Config.py
########################################################################################################################
