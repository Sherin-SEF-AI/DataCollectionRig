"""blucap -- camera-only data collection for Jetson AGX Orin GMSL2 rigs.

The package is split into three strictly separated deliverables:

* ``blucap.engine``  -- the recording daemon. Owns every GStreamer pipeline and
  all session state. Runs as a systemd ``Type=notify`` service and exposes a
  JSON-RPC 2.0 control socket. Nothing in this subpackage imports Qt.
* ``blucap.cli``     -- a thin client of the control socket.
* ``blucap.gui``     -- a thin PyQt6 client of the same socket.

Clients may come and go at any time; recordings never depend on a client
process being alive.
"""

from blucap.version import (
    EVENT_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    METRICS_SCHEMA_VERSION,
    SYNC_HEALTH_SCHEMA_VERSION,
    SYNC_REPORT_SCHEMA_VERSION,
    __version__,
)

__all__ = [
    "__version__",
    "EVENT_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "METRICS_SCHEMA_VERSION",
    "SYNC_HEALTH_SCHEMA_VERSION",
    "SYNC_REPORT_SCHEMA_VERSION",
]
