"""``blucap-gui`` -- the operator dashboard for a running ``blucap-engine``.

**This package is a pure client.** It owns no cameras, no pipelines and no
files. Everything it knows arrives over two Unix sockets that the engine
serves: JSON-RPC 2.0 on ``control.sock`` and newline-delimited JSON on
``events.sock``. Consequently:

* **Closing the GUI never stops a recording.** There is no teardown path here
  that touches a session. :meth:`~blucap.gui.main.MainWindow.closeEvent` stops
  this process's own threads and nothing else; the engine keeps recording,
  exactly as it does when ``blucap status --watch`` is interrupted. An operator
  who closes the window by accident mid-shift loses a view, not data.
* **Nothing in this package imports** :mod:`blucap.engine`. The only engine-side
  code it may touch is :mod:`blucap.cli.client`, which speaks the wire protocol
  and holds no engine state. ``test_gui.py`` asserts this statically, because
  the invariant is easy to break by accident and expensive to discover in the
  field: an in-process import would let a GUI bug reach a recording.
* **Qt stays on this side of the boundary.** The engine must remain importable
  on a rig with no display stack at all, so no engine module may import Qt;
  ``test_gui.py`` asserts that direction too.

Module layout:

``model``
    Qt-free data model: status-dict to tile mapping, the bounded event feed
    backing store, sparkline ring buffers, reconnect backoff. Pure functions
    and dataclasses, so the logic that decides what an operator sees is
    testable without a display.
``bridge``
    The threading boundary. A :class:`~PyQt6.QtCore.QThread` owns the event
    socket, another owns blocking RPC calls, and both hand plain ``dict``/
    ``str`` payloads to the GUI thread through Qt signals. No widget is ever
    touched off the main thread.
``widgets``
    Presentation only: camera tiles, disk gauge, temperature strip, clock
    badge, event feed and the QPainter sparklines.
``main``
    The window that wires those three together, plus the command line.
"""

from __future__ import annotations

__all__: list[str] = []
