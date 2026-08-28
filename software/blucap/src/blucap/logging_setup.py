"""Structured logging configuration.

Two formats are supported and both are useful in different places:

* **Human text** for an operator on an SSH session.
* **JSON objects** for log shipping off a fleet, selected with
  ``runtime.log_json: true`` or ``--log-json``.

Under systemd the engine's stderr is captured by journald, so a syslog priority
prefix (``<4>``) sets the journal's severity without any libsystemd dependency.
The same mechanism carries :mod:`blucap.events` records to the journal at
matching severity, so ``journalctl -u blucap-engine -p warning`` shows exactly
the operational faults and nothing else.

Note that ``events.ndjson`` -- not this logger -- is the authoritative record of
operational faults. Python logging here is for engine diagnostics: what the code
was doing, not what the cameras were doing.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Final, TextIO

__all__ = ["configure_logging", "JsonFormatter", "PriorityPrefixFormatter", "SYSLOG_PRIORITY_BY_LEVEL"]

#: Syslog priorities matching Python log levels, for the journald prefix.
SYSLOG_PRIORITY_BY_LEVEL: Final[dict[int, int]] = {
    logging.DEBUG: 7,
    logging.INFO: 6,
    logging.WARNING: 4,
    logging.ERROR: 3,
    logging.CRITICAL: 2,
}

_RESERVED: Final[frozenset[str]] = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
        "pathname", "process", "processName", "relativeCreated", "stack_info",
        "thread", "threadName", "taskName",
    }
)


def _priority_for(levelno: int) -> int:
    """Map a Python log level onto a syslog priority."""
    for level in (logging.CRITICAL, logging.ERROR, logging.WARNING, logging.INFO, logging.DEBUG):
        if levelno >= level:
            return SYSLOG_PRIORITY_BY_LEVEL[level]
    return SYSLOG_PRIORITY_BY_LEVEL[logging.DEBUG]


class JsonFormatter(logging.Formatter):
    """Formats each record as a single-line JSON object.

    Extra attributes attached to a record via ``logger.info(..., extra={...})``
    are merged into the object, so structured context survives into a log
    aggregator rather than being flattened into the message string.
    """

    def __init__(self, *, priority_prefix: bool = True) -> None:
        """Create the formatter.

        Args:
            priority_prefix: Prepend a ``<N>`` syslog priority so journald
                records the line at matching severity.
        """
        super().__init__()
        self._priority_prefix = priority_prefix

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as JSON."""
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = self.formatStack(record.stack_info)
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value

        line = json.dumps(payload, default=str, separators=(",", ":"))
        if self._priority_prefix:
            return f"<{_priority_for(record.levelno)}>{line}"
        return line


class PriorityPrefixFormatter(logging.Formatter):
    """Human-readable formatter carrying a journald priority prefix."""

    def __init__(self, fmt: str | None = None, *, priority_prefix: bool = True) -> None:
        """Create the formatter.

        Args:
            fmt: Format string; a sensible default is used when None.
            priority_prefix: Prepend a ``<N>`` syslog priority.
        """
        super().__init__(fmt or "%(asctime)s %(levelname)-8s %(name)-24s %(message)s")
        self._priority_prefix = priority_prefix

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as text."""
        line = super().format(record)
        if self._priority_prefix:
            return f"<{_priority_for(record.levelno)}>{line}"
        return line


def configure_logging(
    *,
    level: str = "INFO",
    json_format: bool = False,
    stream: TextIO | None = None,
    priority_prefix: bool | None = None,
) -> None:
    """Configure root logging for the engine or a CLI process.

    Args:
        level: Root log level name.
        json_format: Emit JSON objects instead of human text.
        stream: Destination stream; defaults to stderr, which journald captures.
        priority_prefix: Force the ``<N>`` prefix on or off. When None it is
            enabled only when running under systemd (detected via
            ``$INVOCATION_ID``), so an interactive terminal is not littered with
            ``<6>`` markers.
    """
    import os

    if priority_prefix is None:
        priority_prefix = bool(os.environ.get("INVOCATION_ID") or os.environ.get("JOURNAL_STREAM"))

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(
        JsonFormatter(priority_prefix=priority_prefix)
        if json_format
        else PriorityPrefixFormatter(priority_prefix=priority_prefix)
    )

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # GStreamer's Python bindings are chatty at DEBUG and would drown the
    # engine's own diagnostics.
    logging.getLogger("gi").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
