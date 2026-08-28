"""Offline exporters that turn a recorded session into a shareable artefact.

Everything in this subpackage runs *after* recording, on a session directory
that is closed and complete. Nothing here is imported by the engine, and
nothing here may ever run inside a recording process: exporting is CPU- and
IO-heavy, and a session in progress must not compete with it.

The only exporter today is :mod:`blucap.export.mcap_export`, which remuxes a
session into one MCAP file for Foxglove Studio without re-encoding a single
frame. Its third-party dependencies -- the ``mcap`` package and the system
GStreamer bindings -- are imported lazily inside the functions that need them,
so importing this package is always safe even on a machine that has neither.
"""

from blucap.export.mcap_export import (
    COMPRESSED_VIDEO_JSONSCHEMA,
    MCAP_EXPORT_SCHEMA_VERSION,
    MESSAGE_ENCODING,
    METADATA_RECORD_NAME,
    RESULT_METADATA_RECORD_NAME,
    SCHEMA_ENCODING,
    SCHEMA_NAME,
    TOPIC_TEMPLATE,
    ExportError,
    ExportResult,
    GstDemuxError,
    export_session,
)

__all__ = [
    "COMPRESSED_VIDEO_JSONSCHEMA",
    "MCAP_EXPORT_SCHEMA_VERSION",
    "MESSAGE_ENCODING",
    "METADATA_RECORD_NAME",
    "RESULT_METADATA_RECORD_NAME",
    "SCHEMA_ENCODING",
    "SCHEMA_NAME",
    "TOPIC_TEMPLATE",
    "ExportError",
    "ExportResult",
    "GstDemuxError",
    "export_session",
]
