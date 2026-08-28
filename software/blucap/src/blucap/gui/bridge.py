"""The threading boundary between the engine's sockets and the GUI thread.

Two kinds of blocking work must never happen on the Qt main thread:

* **Reading the event socket**, which blocks for as long as the engine has
  nothing to say. :class:`EventStreamThread` owns that socket for the life of
  the process and reconnects with backoff when it drops.
* **JSON-RPC calls**, which block until the engine answers. ``start`` builds
  six pipelines and waits for every encoder to preroll, which is measured at
  30-60 s on this rig. :class:`RpcChannel` runs those on a worker thread.

Both hand results to the GUI thread as plain ``dict``/``str``/``float``
payloads over Qt signals, which Qt queues across the thread boundary. **No
widget is touched off the main thread**, and no Qt object created on the GUI
thread is passed into a worker.

The wire protocol itself is not reimplemented here: :mod:`blucap.cli.client`
already speaks it, is what ``blucap status --watch`` uses in production, and is
the only engine-side module this package is permitted to import.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from PyQt6.QtCore import QObject, QThread
from PyQt6.QtCore import pyqtSignal as Signal
from PyQt6.QtCore import pyqtSlot as Slot

from blucap.cli.client import EngineClient, EngineError, EngineUnavailable, stream_events
from blucap.gui.model import ReconnectBackoff

__all__ = ["EventStreamThread", "RpcChannel", "RpcWorker", "START_TIMEOUT_S", "STOP_TIMEOUT_S", "QUICK_TIMEOUT_S"]

#: ``start`` timeout. Six pipelines must reach PLAYING and every encoder must
#: preroll at 1920x1536; the CLI uses the same generous value for the same
#: reason. A tight timeout here would report a failure for a start that is
#: actually succeeding, and then the operator would "retry" into an error.
START_TIMEOUT_S: Final[float] = 180.0

#: ``stop`` timeout. Finalising flushes every muxer and fsyncs the manifest.
STOP_TIMEOUT_S: Final[float] = 60.0

#: Timeout for calls that only read engine memory (``metrics_window``) or flip
#: one pipeline branch (``thumbnails``).
QUICK_TIMEOUT_S: Final[float] = 15.0

#: Socket timeout inside the event reader. Only bounds a single ``recv``; the
#: reader loops on timeout, so this does not limit how long a quiet engine may
#: stay connected.
_EVENT_POLL_TIMEOUT_S: Final[float] = 2.0

#: How long shutdown waits for a worker thread before abandoning it. The event
#: reader normally returns within one status period (2 s).
_JOIN_TIMEOUT_MS: Final[int] = 3000


class EventStreamThread(QThread):
    """Owns the event socket and re-emits every frame as a Qt signal.

    Connecting to ``events.sock`` *is* the subscription, so the whole protocol
    is: connect, read newline-delimited JSON, reconnect on failure. Frames are
    emitted as the plain parsed dicts they arrive as; interpreting them is the
    GUI thread's job.

    "Connected" is reported when the first frame arrives rather than when the
    socket opens, so it means *receiving data*, which is the property the
    operator's banner should reflect. The engine sends a status frame every
    2 s, so the delay is bounded by that.

    Signals:
        status_received: One ``status`` frame's ``status`` object.
        event_received: One ``event`` frame's ``event`` object.
        thumbnail_received: One whole ``thumbnail`` frame.
        connected: The stream is delivering frames.
        disconnected: ``(reason, retry_in_s)`` -- the stream is down and will
            be retried after that delay.
    """

    status_received = Signal(object)
    event_received = Signal(object)
    thumbnail_received = Signal(object)
    connected = Signal()
    disconnected = Signal(str, float)

    def __init__(self, event_socket: Path, parent: QObject | None = None) -> None:
        """Create the reader.

        Args:
            event_socket: Path to ``events.sock``.
            parent: Qt parent.
        """
        super().__init__(parent)
        self._event_socket = event_socket
        self._backoff = ReconnectBackoff()
        # A threading.Event rather than a flag: it makes the backoff sleep
        # interruptible, so closing the window during a 10 s retry wait returns
        # immediately instead of after the wait.
        self._stop = threading.Event()

    def stop(self) -> None:
        """Ask the reader to finish and wait briefly for it.

        Bounded on purpose. The reader can be parked inside ``recv`` on a
        connected-but-silent engine, and a dashboard that refuses to close
        because the engine is wedged is a worse failure than a thread torn down
        at process exit. Nothing is lost either way: this thread owns only a
        socket and a parse buffer, and **the engine's recording does not depend
        on this process at all**.
        """
        self._stop.set()
        self.requestInterruption()
        if not self.wait(_JOIN_TIMEOUT_MS):
            self.terminate()
            self.wait(500)

    def run(self) -> None:  # noqa: D102 -- QThread override, documented on the class
        while not self._stop.is_set():
            reason = self._consume_stream()
            if self._stop.is_set():
                return
            delay = self._backoff.next_delay()
            self.disconnected.emit(reason, delay)
            # Waiting on the stop event rather than sleeping keeps the retry
            # loop off the CPU while the engine is down, which is requirement
            # ten: a dashboard left open against a stopped engine must idle.
            self._stop.wait(delay)

    def _consume_stream(self) -> str:
        """Read frames until the stream ends, returning why it ended."""
        live = False
        try:
            for frame in stream_events(self._event_socket, timeout=_EVENT_POLL_TIMEOUT_S):
                if self._stop.is_set() or self.isInterruptionRequested():
                    return "stopping"
                if not live:
                    live = True
                    self._backoff.reset()
                    self.connected.emit()
                self._dispatch(frame)
        except EngineUnavailable as exc:
            # First line only: the client's guidance is several lines of shell
            # commands, which belongs in a terminal, not a one-line banner.
            return str(exc).splitlines()[0]
        except OSError as exc:
            return f"event socket error: {exc}"
        return "engine closed the event stream" if live else "engine is not sending events"

    def _dispatch(self, frame: Mapping[str, Any]) -> None:
        """Route one parsed frame to the matching signal.

        Unknown frame types are ignored rather than logged loudly: the engine
        is allowed to add frame types, and an older GUI should keep working.
        """
        kind = frame.get("type")
        if kind == "status":
            status = frame.get("status")
            if isinstance(status, Mapping):
                self.status_received.emit(dict(status))
        elif kind == "event":
            event = frame.get("event")
            if isinstance(event, Mapping):
                self.event_received.emit(dict(event))
        elif kind == "thumbnail":
            self.thumbnail_received.emit(dict(frame))


class RpcWorker(QObject):
    """Executes one blocking JSON-RPC call at a time on its own thread.

    Each call opens its own short-lived :class:`~blucap.cli.client.EngineClient`,
    exactly as every CLI subcommand does. A connection held open across an idle
    GUI would be a connection to revalidate after every engine restart, and the
    control socket is cheap to open.

    Signals:
        succeeded: ``(method, result, context)``.
        failed: ``(method, message, context)``.
    """

    succeeded = Signal(str, object, object)
    failed = Signal(str, str, object)

    def __init__(self, control_socket: Path, parent: QObject | None = None) -> None:
        """Create the worker.

        Args:
            control_socket: Path to ``control.sock``.
            parent: Qt parent. Must be ``None`` when the worker is moved to
                another thread.
        """
        super().__init__(parent)
        self._control_socket = control_socket

    @Slot(str, object, float, object)
    def invoke(self, method: str, params: object, timeout: float, context: object) -> None:
        """Run one call and report the outcome.

        Args:
            method: JSON-RPC method name.
            params: Named parameters as a mapping.
            timeout: Socket timeout for this call.
            context: Opaque value echoed back with the result, used by the GUI
                to correlate a reply with the widget that asked for it.
        """
        arguments = dict(params) if isinstance(params, Mapping) else {}
        try:
            with EngineClient(self._control_socket, timeout=timeout) as client:
                result = client.call(method, **arguments)
        except EngineError as exc:
            # Covers EngineUnavailable too. One line: the rest of the client's
            # guidance is shell instructions for a terminal user.
            self.failed.emit(method, str(exc).splitlines()[0], context)
            return
        except Exception as exc:  # noqa: BLE001 -- a worker must never die
            self.failed.emit(method, f"{type(exc).__name__}: {exc}", context)
            return
        self.succeeded.emit(method, result, context)


class RpcChannel(QObject):
    """A worker thread plus the queued-signal plumbing to reach it.

    :meth:`call` is safe to invoke from the GUI thread and returns immediately;
    the reply arrives later on :attr:`succeeded` or :attr:`failed`, on the GUI
    thread. Calls are serialised, which is what a control channel wants: two
    overlapping ``start`` requests would be a bug, not a feature.

    Because they serialise, the window uses one channel for session control
    (whose calls take a minute) and another for quick calls, so toggling a
    thumbnail does not queue behind a ``start``.

    Signals:
        succeeded: ``(method, result, context)``.
        failed: ``(method, message, context)``.
    """

    succeeded = Signal(str, object, object)
    failed = Signal(str, str, object)

    _request = Signal(str, object, float, object)

    def __init__(self, control_socket: Path, *, name: str, parent: QObject | None = None) -> None:
        """Start the worker thread.

        Args:
            control_socket: Path to ``control.sock``.
            name: Thread name, so the channel is identifiable in a debugger or
                in ``top -H`` during a slow start.
            parent: Qt parent.
        """
        super().__init__(parent)
        self._thread = QThread()
        self._thread.setObjectName(name)
        self._worker = RpcWorker(control_socket)
        self._worker.moveToThread(self._thread)
        # Queued because emitter and receiver live on different threads; Qt
        # picks that automatically and copies the arguments across.
        self._request.connect(self._worker.invoke)
        self._worker.succeeded.connect(self.succeeded)
        self._worker.failed.connect(self.failed)
        self._thread.start()

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float = QUICK_TIMEOUT_S,
        context: object = None,
    ) -> None:
        """Queue one call. Returns immediately.

        Args:
            method: JSON-RPC method name.
            params: Named parameters.
            timeout: Socket timeout for this call.
            context: Opaque value echoed back with the reply.
        """
        self._request.emit(method, dict(params or {}), float(timeout), context)

    def shutdown(self) -> None:
        """Stop the worker thread, bounded.

        A call in flight keeps the worker's event loop busy, so ``quit`` cannot
        take effect until it returns -- and a ``start`` can be 60 s in. The
        thread is abandoned rather than waited on, which is safe in both
        directions: the GUI's signals are disconnected first so no reply can
        reach a destroyed widget, and the engine finishes the operation
        server-side regardless, because **the engine never depends on a client
        staying connected**.
        """
        self._worker.succeeded.disconnect(self.succeeded)
        self._worker.failed.disconnect(self.failed)
        self._thread.quit()
        if not self._thread.wait(_JOIN_TIMEOUT_MS):
            self._thread.terminate()
            self._thread.wait(500)
