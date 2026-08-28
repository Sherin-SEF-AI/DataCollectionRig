"""BluCap Studio: offline inspection of recorded sessions.

The capture engine writes sessions; :mod:`blucap.gui` watches a session being
recorded. Neither reads a session back. This package does: it turns a directory
under ``blucap-sessions`` into something you can look at -- synchronised
multi-camera playback, sensor graphs, frame-sync diagnostics, a perception
stack and an edge-case miner.

Two boundaries are deliberate and enforced by ``tests/test_gui.py``:

* :mod:`blucap.gui` must never import :mod:`blucap.engine`, and the engine must
  never import Qt. Studio is a third package precisely so it can import the pure
  readers (:mod:`blucap.session`, :mod:`blucap.sidecar`,
  :mod:`blucap.sensors.records`) *and* Qt without violating either rule.
* Everything under :mod:`blucap.studio.data` is Qt-free and importable from a
  plain script, so extraction runs headless in CI and on a machine with no
  display.

The one invariant that matters for correctness everywhere in this package: the
six cameras are **free-running**, so a frame index is not an instant. Every
cross-camera and cross-sensor join goes through ``mono_ns``. See
:mod:`blucap.studio.data.sync`.
"""

from __future__ import annotations

__all__ = ["__version__"]

#: Studio's own version, recorded in extracted dataset manifests so a dataset
#: can be traced to the code that produced it. Independent of ``blucap.version``
#: because Studio reads sessions it did not write.
__version__ = "0.1.0"
