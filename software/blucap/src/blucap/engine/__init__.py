"""The blucap recording engine.

The engine daemon owns every GStreamer pipeline and all session state. It is the
only component that touches capture hardware; the CLI and the GUI are thin
clients of its control socket and can come and go without affecting a recording.

Threading model -- this is pinned deliberately and must not drift:

* **One GLib.MainLoop on a dedicated thread** owns all GStreamer bus handling
  and every pipeline state change. See :mod:`blucap.engine.glib_bridge`.
* **One asyncio event loop on the main thread** owns the control API, event
  fan-out, metrics sampling and the health state machine.
* The bridge between them is one-way-immutable in each direction: GStreamer
  callbacks post frozen messages to asyncio via ``call_soon_threadsafe``, and
  asyncio requests pipeline actions via ``GLib.idle_add``. No mutable state is
  shared across the boundary, and no Qt import exists anywhere in this package.

Module map:

* :mod:`blucap.engine.pipeline`     -- pipeline construction, real and simulate
* :mod:`blucap.engine.glib_bridge`  -- the GLib thread and the two-way bridge
* :mod:`blucap.engine.preflight`    -- element and device checks, clamp detection
* :mod:`blucap.engine.camera`       -- per-camera runtime and frame accounting
* :mod:`blucap.engine.sync_monitor` -- trigger-slot grouping and spread maths
* :mod:`blucap.engine.health`       -- per-camera and engine health state machine
* :mod:`blucap.engine.watchdog`     -- stall, disk and thermal watchdogs
* :mod:`blucap.engine.rpc`          -- JSON-RPC 2.0 control and event sockets
* :mod:`blucap.engine.engine`       -- the orchestrator tying it all together
"""

from __future__ import annotations

__all__ = ["__doc__"]
