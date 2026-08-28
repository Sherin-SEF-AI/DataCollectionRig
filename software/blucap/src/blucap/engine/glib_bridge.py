"""The GLib thread and the GLib <-> asyncio bridge.

The engine runs two event loops and pins responsibility between them exactly:

* A **GLib.MainLoop on a dedicated thread** owns every GStreamer bus watch and
  every pipeline state change. GStreamer's state changes can block -- a
  ``set_state(NULL)`` on a wedged v4l2src can take seconds -- so they must never
  run on the loop that is also answering the control socket and pinging the
  systemd watchdog.
* The **asyncio loop on the main thread** owns the control API, event fan-out,
  metrics sampling and the health state machine.

The bridge is deliberately asymmetric and carries no shared mutable state:

* GStreamer -> asyncio: callbacks build a frozen message and hand it over with
  ``loop.call_soon_threadsafe``. Nothing the GStreamer thread posts is ever
  mutated afterwards, so there is nothing to lock.
* asyncio -> GStreamer: work is queued with ``GLib.idle_add`` so it executes on
  the GLib thread. :meth:`GLibBridge.call` additionally awaits the result via a
  future resolved back on the asyncio loop, which lets asyncio code request a
  pipeline transition and know when it finished without ever touching a
  GStreamer object itself.

Getting this boundary wrong is the classic way a capture daemon deadlocks in the
field, so the rule is absolute: **no asyncio code calls a Gst method directly,
and no GStreamer callback touches engine state.**
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, Final, TypeVar

__all__ = ["GLibBridge", "GstUnavailableError", "ensure_gst", "gst_version_tuple"]

T = TypeVar("T")

#: How long :meth:`GLibBridge.stop` waits for the GLib thread to exit before
#: giving up and reporting the failure. The engine promises a clean stop in
#: under 5 s, so this must stay well inside that budget.
_THREAD_JOIN_TIMEOUT_S: Final[float] = 3.0


class GstUnavailableError(RuntimeError):
    """Raised when PyGObject or the GStreamer typelib cannot be imported.

    On JetPack these come from the ``python3-gi`` and ``gir1.2-gstreamer-1.0``
    system packages; pip cannot install the NVIDIA-patched stack. The message
    says so, because "No module named gi" on its own sends people down the wrong
    path.
    """


_gst_lock = threading.Lock()
_gst_initialised = False


def ensure_gst() -> tuple[Any, Any, Any]:
    """Import and initialise GStreamer exactly once.

    ``Gst.init`` is not reentrant-safe across threads, so initialisation is
    guarded. Importing lazily also keeps the CLI usable on a machine without the
    GStreamer bindings: ``blucap status`` talks to a socket and has no reason to
    need them.

    Returns:
        The ``Gst``, ``GLib`` and ``GstApp`` modules.

    Raises:
        GstUnavailableError: If the bindings or typelibs are missing.
    """
    global _gst_initialised
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import GLib, Gst, GstApp
    except (ImportError, ValueError) as exc:
        raise GstUnavailableError(
            "GStreamer Python bindings are unavailable: "
            f"{exc}\n"
            "  On JetPack/Ubuntu install the SYSTEM packages (pip cannot provide the\n"
            "  NVIDIA-patched GStreamer stack):\n"
            "    sudo apt install python3-gi gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \\\n"
            "                     gstreamer1.0-plugins-good gstreamer1.0-plugins-bad\n"
            "  If blucap is installed in a virtualenv, create it with --system-site-packages."
        ) from exc

    with _gst_lock:
        if not _gst_initialised:
            Gst.init(None)
            _gst_initialised = True
    return Gst, GLib, GstApp


def gst_version_tuple() -> tuple[int, int, int]:
    """Return the GStreamer core version as ``(major, minor, micro)``.

    Raises:
        GstUnavailableError: If the bindings are missing.
    """
    gst, _glib, _app = ensure_gst()
    major, minor, micro, _nano = gst.version()
    return major, minor, micro


class GLibBridge:
    """Owns the GLib main loop thread and marshals work across the boundary.

    The bridge is created once per engine process, started before any pipeline
    is built and stopped after every pipeline has been torn down.
    """

    def __init__(self, asyncio_loop: asyncio.AbstractEventLoop, *, thread_name: str = "blucap-glib") -> None:
        """Create the bridge.

        Args:
            asyncio_loop: The asyncio loop that owns engine state. Messages from
                the GStreamer side are delivered onto this loop.
            thread_name: Name of the GLib thread, so it is identifiable in
                ``gdb``, ``py-spy`` and thread dumps during a field
                investigation.
        """
        self._asyncio_loop = asyncio_loop
        self._thread_name = thread_name
        self._glib_loop: Any | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stopped = threading.Event()
        self._start_error: BaseException | None = None
        self._gst: Any | None = None
        self._glib: Any | None = None

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        """Start the GLib main loop on its own thread and wait until it runs.

        Blocks until the loop is actually iterating, so that a caller which
        immediately schedules work cannot lose it to a race.

        Raises:
            GstUnavailableError: If GStreamer is not importable.
            RuntimeError: If the bridge is already running or the thread failed
                to start its loop.
        """
        if self._thread is not None:
            raise RuntimeError("GLibBridge is already started")

        self._gst, self._glib, _app = ensure_gst()
        self._ready.clear()
        self._stopped.clear()
        self._start_error = None

        self._thread = threading.Thread(target=self._run, name=self._thread_name, daemon=True)
        self._thread.start()

        if not self._ready.wait(timeout=10.0):
            raise RuntimeError("GLib main loop failed to start within 10 s")
        if self._start_error is not None:
            raise RuntimeError(f"GLib main loop failed to start: {self._start_error}")

    def _run(self) -> None:
        """Thread body: create and run the GLib main loop.

        Uses the default main context. ``Gst.Bus.add_watch`` attaches to that
        context, and exactly one thread iterates it, which is what makes the
        model safe.
        """
        assert self._glib is not None
        try:
            self._glib_loop = self._glib.MainLoop()
            # Signal readiness from inside the loop so that "ready" genuinely
            # means "idle callbacks will now be dispatched".
            self._glib.idle_add(self._signal_ready)
            self._glib_loop.run()
        except BaseException as exc:  # noqa: BLE001 -- must be reported, not swallowed
            self._start_error = exc
            self._ready.set()
        finally:
            self._stopped.set()

    def _signal_ready(self) -> bool:
        """Idle callback that marks the loop as running. Runs once."""
        self._ready.set()
        return False  # GLib.SOURCE_REMOVE

    def stop(self, *, timeout: float = _THREAD_JOIN_TIMEOUT_S) -> bool:
        """Stop the GLib loop and join its thread.

        Args:
            timeout: Seconds to wait for the thread to exit.

        Returns:
            True if the thread exited cleanly. False means the GLib thread is
            wedged -- the caller should report it rather than hang, since the
            thread is a daemon and will not block process exit.
        """
        if self._thread is None:
            return True
        loop = self._glib_loop
        if loop is not None and self._glib is not None:
            # quit() must itself be marshalled onto the GLib thread; calling it
            # from outside races with the loop's own iteration.
            self._glib.idle_add(self._quit_loop)
        self._thread.join(timeout=timeout)
        exited = not self._thread.is_alive()
        if exited:
            self._thread = None
            self._glib_loop = None
        return exited

    def _quit_loop(self) -> bool:
        """Idle callback that quits the GLib main loop."""
        if self._glib_loop is not None:
            self._glib_loop.quit()
        return False

    @property
    def running(self) -> bool:
        """Whether the GLib loop thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------- asyncio -> GLib

    def post(self, func: Callable[..., Any], *args: Any) -> None:
        """Run ``func`` on the GLib thread, fire and forget.

        Args:
            func: Callable to execute on the GLib thread.
            *args: Positional arguments for it.

        Raises:
            RuntimeError: If the bridge is not running.
        """
        if self._glib is None or not self.running:
            raise RuntimeError("GLibBridge is not running; cannot post work to the GLib thread")

        def _invoke() -> bool:
            try:
                func(*args)
            except Exception:  # noqa: BLE001
                # An exception escaping an idle callback would tear down the GLib
                # main loop and silently stop every pipeline. Contain it here and
                # let the caller's own error handling observe the effect.
                pass
            return False

        self._glib.idle_add(_invoke)

    async def call(self, func: Callable[..., T], *args: Any, timeout: float | None = 15.0) -> T:
        """Run ``func`` on the GLib thread and await its result.

        This is how asyncio code performs a pipeline state change without ever
        touching a GStreamer object on its own thread.

        Args:
            func: Callable to execute on the GLib thread.
            *args: Positional arguments for it.
            timeout: Seconds to wait, or None to wait indefinitely. A finite
                timeout is strongly preferred: a wedged v4l2src can make
                ``set_state`` block forever, and the engine must stay responsive.

        Returns:
            Whatever ``func`` returned.

        Raises:
            RuntimeError: If the bridge is not running.
            asyncio.TimeoutError: If the call did not finish in time.
            Exception: Whatever ``func`` raised, re-raised on the asyncio side.
        """
        if self._glib is None or not self.running:
            raise RuntimeError("GLibBridge is not running; cannot call into the GLib thread")

        future: Future[T] = Future()

        def _invoke() -> bool:
            if not future.set_running_or_notify_cancel():
                return False
            try:
                future.set_result(func(*args))
            except BaseException as exc:  # noqa: BLE001 -- propagated to the awaiter
                future.set_exception(exc)
            return False

        self._glib.idle_add(_invoke)
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout)

    # ------------------------------------------------------- GLib -> asyncio

    def to_asyncio(self, func: Callable[..., Any], *args: Any) -> None:
        """Deliver a message from the GStreamer thread onto the asyncio loop.

        Called from pad probes and bus watches. Must never block: a pad probe
        runs on the streaming thread, and blocking it stalls capture for that
        camera.

        Args:
            func: Callable to run on the asyncio loop.
            *args: Immutable arguments. Passing anything mutable across this
                boundary defeats the whole design.
        """
        try:
            self._asyncio_loop.call_soon_threadsafe(func, *args)
        except RuntimeError:
            # The asyncio loop is already closed, which happens during shutdown
            # while pipelines are still draining. Dropping late telemetry is
            # correct; raising here would surface as a GStreamer error instead.
            pass

    @property
    def asyncio_loop(self) -> asyncio.AbstractEventLoop:
        """The asyncio loop this bridge delivers messages to."""
        return self._asyncio_loop

    @property
    def gst(self) -> Any:
        """The initialised ``Gst`` module.

        Raises:
            RuntimeError: If the bridge has not been started.
        """
        if self._gst is None:
            raise RuntimeError("GLibBridge has not been started; Gst is not initialised")
        return self._gst

    @property
    def glib(self) -> Any:
        """The ``GLib`` module.

        Raises:
            RuntimeError: If the bridge has not been started.
        """
        if self._glib is None:
            raise RuntimeError("GLibBridge has not been started; GLib is not available")
        return self._glib
