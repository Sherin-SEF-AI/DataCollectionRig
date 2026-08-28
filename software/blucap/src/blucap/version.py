"""Version and on-disk schema constants.

Every artefact blucap writes carries a ``schema_version`` so that downstream
annotation tooling can detect format changes rather than silently
misinterpreting a field. Bump the specific schema constant -- not
``__version__`` -- whenever the shape of that artefact changes.
"""

from __future__ import annotations

__version__: str = "1.0.0"

#: Schema of each line in ``events.ndjson`` and the global engine event log.
EVENT_SCHEMA_VERSION: int = 1

#: Schema of each line in ``metrics.jsonl``.
#:
#: v2 adds the ``per_sensor`` block carrying IMU and GNSS sample rates, gap
#: counts and fix quality alongside the existing ``per_camera`` block.
METRICS_SCHEMA_VERSION: int = 2

#: Schema of each line in ``sync_health.jsonl``.
SYNC_HEALTH_SCHEMA_VERSION: int = 1

#: Schema of ``manifest.json``.
#:
#: v2 adds the ``sensors`` map and ``per_sensor_totals``, and extends the
#: ``clock`` block with a ``gnss`` sub-block. The v1 note asserting the rig has
#: no GNSS time source is no longer written.
MANIFEST_SCHEMA_VERSION: int = 2

#: Schema of ``sync_report.json``.
#:
#: v2 adds the top-level ``per_sensor`` key. Every v1 key keeps its meaning and
#: its type, so a v1 reader that accesses fields by name still works.
SYNC_REPORT_SCHEMA_VERSION: int = 2

#: Column header written to every ``frames_<cam>_<seg>.csv`` sidecar.
SIDECAR_SCHEMA_VERSION: int = 1

#: Column header written to every ``samples_<sensor>_<seg>.csv`` sidecar.
#:
#: Separate from :data:`SIDECAR_SCHEMA_VERSION` because the two artefacts have
#: different columns and will evolve independently: a camera sidecar describes
#: one frame, a sensor sidecar one sample plus the clock model that dated it.
SENSOR_SIDECAR_SCHEMA_VERSION: int = 1

#: Schema of each line in ``sensor_health.jsonl``.
SENSOR_HEALTH_SCHEMA_VERSION: int = 1
