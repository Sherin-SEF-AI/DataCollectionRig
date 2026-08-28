"""Qt-free data model behind the GUI.

Everything that decides *what the operator sees* lives here: the mapping from
the engine's status document to per-tile state, the bounded event feed, the
sparkline ring buffers and the reconnect backoff. None of it imports Qt.

That split is deliberate. The widgets in :mod:`blucap.gui.widgets` should be
dumb enough to be obviously correct by reading them, while the parts that can
actually be *wrong* -- a missing camera rendered as zero instead of absent, an
unavailable metric rendered as ``0`` instead of a dash, an event feed that
grows for twelve hours -- are plain functions and dataclasses with tests.

Two conventions run through this module:

* **Absent is not zero.** A camera missing from ``status["cameras"]`` (an idle
  engine, or one that disabled the camera) yields a tile that says so. A metric
  the platform does not report (``encoder_util_pct`` and ``emc_util_pct`` are
  always ``None`` on L4T R39) renders as :data:`DASH`. Showing ``0.0`` for
  "not measured" is the one failure mode that would actively mislead an
  operator into trusting a rig that is not working.
* **Parse leniently, never drop.** Frames are read with ``.get()`` and unknown
  enum values are kept rather than raising, because a GUI that blanks its event
  feed when the engine adds a category is worse than one that shows a row it
  does not have a colour for.
"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from blucap.events import Severity

__all__ = [
    "DASH",
    "ENCODER_UNAVAILABLE_NOTE",
    "PALETTE",
    "HEALTH_COLOURS",
    "SEVERITY_COLOURS",
    "LEVEL_COLOURS",
    "EVENT_FEED_CAP",
    "SPARKLINE_WINDOW_S",
    "CameraTileState",
    "EventRow",
    "DiskState",
    "ThermalZone",
    "ThermalState",
    "ClockState",
    "SensorTileState",
    "sensor_tiles_from_status",
    "SessionState",
    "SystemState",
    "EngineState",
    "SparkPoint",
    "SparklineSeries",
    "ReconnectBackoff",
    "fmt_optional",
    "parse_severity",
    "camera_ids_from_status",
    "camera_tile_state",
    "spread_from_ring",
    "cpu_from_ring",
]

#: Rendered in place of any value the engine reports as ``None``.
#:
#: The engine distinguishes "measured as zero" from "not measured"; so must the
#: dashboard. See the module docstring.
DASH: Final[str] = "—"

#: How many event rows the feed retains. At the WARN-and-above filter a healthy
#: twelve-hour shift produces a few dozen rows, and a rig melting down produces
#: thousands; the cap bounds the pathological case without ever hiding useful
#: history in the normal one.
EVENT_FEED_CAP: Final[int] = 500

#: Sparkline window, matched to the engine's ``metrics.ring_minutes`` default so
#: a reconnect can repopulate the whole visible chart from ``metrics_window``.
SPARKLINE_WINDOW_S: Final[float] = 600.0

#: Hard point cap per series, a backstop independent of the time window: if the
#: engine ever streamed faster than its 2 s cadence, memory must still be bounded.
_SPARKLINE_MAX_POINTS: Final[int] = 4096

#: Dark palette. The rig runs in a vehicle, often at night, where a white
#: dashboard is genuinely hard to look away from.
PALETTE: Final[dict[str, str]] = {
    "bg": "#12151a",
    "panel": "#1a1e26",
    "panel_alt": "#20252f",
    "border": "#2c333f",
    "text": "#e4e8ef",
    "muted": "#8b93a1",
    "accent": "#58a6ff",
    "ok": "#3fb950",
    "warn": "#d8a02b",
    "degraded": "#c26ee0",
    "failed": "#f4564a",
    "critical": "#ff7b72",
}

#: Camera and engine health states, as emitted by ``blucap.engine.health``.
HEALTH_COLOURS: Final[dict[str, str]] = {
    "OK": PALETTE["ok"],
    "WARN": PALETTE["warn"],
    "DEGRADED": PALETTE["degraded"],
    "FAILED": PALETTE["failed"],
}

#: Event severities.
SEVERITY_COLOURS: Final[dict[str, str]] = {
    "DEBUG": PALETTE["muted"],
    "INFO": PALETTE["text"],
    "WARN": PALETTE["warn"],
    "ERROR": PALETTE["failed"],
    "CRITICAL": PALETTE["critical"],
}

#: Watchdog level strings used by the disk, thermal and sync blocks.
LEVEL_COLOURS: Final[dict[str, str]] = {
    "ok": PALETTE["ok"],
    "warn": PALETTE["warn"],
    "critical": PALETTE["failed"],
    "fail": PALETTE["failed"],
    "unknown": PALETTE["muted"],
}


def fmt_optional(value: Any, spec: str = "", *, dash: str = DASH) -> str:
    """Format a value, rendering ``None`` as a dash rather than a number.

    Args:
        value: The value to render. ``None`` means the engine did not measure
            it, which is not the same as measuring zero.
        spec: A :func:`format` spec applied to non-``None`` values.
        dash: Placeholder for ``None``.

    Returns:
        The formatted string, or ``dash``.
    """
    if value is None:
        return dash
    if spec:
        try:
            return format(value, spec)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def parse_severity(value: Any) -> Severity | None:
    """Coerce a wire severity string to a :class:`~blucap.events.Severity`.

    Args:
        value: The ``severity`` field of an event frame.

    Returns:
        The matching severity, or ``None`` when the engine sent one this build
        does not know. Callers must keep such rows: a newer engine is a reason
        to show an unstyled row, not to hide an operational fault.
    """
    try:
        return Severity(str(value))
    except ValueError:
        return None


def _colour_for_health(health: str | None) -> str:
    """Palette entry for a camera/engine health string."""
    return HEALTH_COLOURS.get(str(health).upper(), PALETTE["muted"])


def _colour_for_level(level: str | None) -> str:
    """Palette entry for a watchdog level string."""
    return LEVEL_COLOURS.get(str(level).lower(), PALETTE["muted"])


def _as_float(value: Any) -> float | None:
    """Coerce a wire value to float, returning ``None`` for anything else.

    A malformed number from the engine must degrade to "not measured" rather
    than raise inside a paint or a status handler.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    """Coerce a wire value to int, returning ``None`` for anything else."""
    number = _as_float(value)
    return None if number is None else int(number)


# --------------------------------------------------------------- camera tiles


@dataclass(frozen=True, slots=True)
class CameraTileState:
    """Everything one camera tile renders, derived from one status frame.

    ``present`` is the field that matters. An idle engine reports
    ``"cameras": {}``, and a rig with a disabled camera drops it from the map
    entirely, so every other field here is ``None`` in the absent case and the
    tile must say "no data" instead of drawing zeros.

    Attributes:
        camera_id: Configured camera id this tile is bound to.
        present: Whether the camera appeared in ``status["cameras"]``.
        state: Pipeline state string (``running``, ``disabled``, ...).
        health: ``OK`` / ``WARN`` / ``DEGRADED`` / ``FAILED``, or ``None``.
        fps_1s: Instantaneous frame rate.
        fps_60s: One-minute average frame rate.
        drops_total: Session-cumulative dropped frames.
        drops_60s: Drops in the last minute, from the health tracker.
        offset_us: This camera's median signed offset within the trigger slot,
            from ``sync.per_camera_median_offset_us``. ``None`` when sync has
            not evaluated (fewer than ``min_cameras_for_spread`` reporting).
        last_frame_age_ms: Age of the most recent frame observation.
        segment: Current segment index.
        device: Configured device node.
        role: Configured lens role.
        position: Configured mounting position.
        disabled_reason: Why the engine disabled the camera, if it did.
    """

    camera_id: str
    present: bool = False
    state: str | None = None
    health: str | None = None
    fps_1s: float | None = None
    fps_60s: float | None = None
    drops_total: int | None = None
    drops_60s: int | None = None
    offset_us: float | None = None
    last_frame_age_ms: float | None = None
    segment: int | None = None
    device: str | None = None
    role: str | None = None
    position: str | None = None
    disabled_reason: str | None = None

    @property
    def health_colour(self) -> str:
        """Colour for the tile's health dot and border."""
        if not self.present:
            return PALETTE["muted"]
        return _colour_for_health(self.health)

    @property
    def health_text(self) -> str:
        """Health label, or an explicit absence marker."""
        if not self.present:
            return "ABSENT"
        return str(self.health).upper() if self.health else "UNKNOWN"

    def fps_text(self) -> str:
        """``fps_1s`` with the 60 s average in brackets."""
        if not self.present:
            return DASH
        return f"{fmt_optional(self.fps_1s, '.1f')} ({fmt_optional(self.fps_60s, '.1f')})"

    def drops_text(self) -> str:
        """Cumulative drops with the last-minute count in brackets."""
        if not self.present:
            return DASH
        return f"{fmt_optional(self.drops_total)} ({fmt_optional(self.drops_60s)}/60s)"

    def offset_text(self) -> str:
        """Signed slot offset in microseconds.

        Signed on purpose: which side of the trigger slot a camera sits on is
        what distinguishes one slow link from a rig-wide trigger problem.
        """
        if self.offset_us is None:
            return DASH
        return f"{self.offset_us:+.0f} µs"

    def age_text(self) -> str:
        """Age of the last observed frame."""
        if not self.present or self.last_frame_age_ms is None:
            return DASH
        return f"{self.last_frame_age_ms:.0f} ms"

    def age_colour(self, stall_ms: float) -> str:
        """Colour the frame age against the watchdog's stall threshold.

        Args:
            stall_ms: ``watchdog.stall_ms`` from the config -- the age at which
                the engine itself would restart the camera.

        Returns:
            A palette colour. Amber from half the stall threshold, red at it,
            so the operator sees a camera going quiet before the engine acts.
        """
        if not self.present or self.last_frame_age_ms is None:
            return PALETTE["muted"]
        if self.last_frame_age_ms >= stall_ms:
            return PALETTE["failed"]
        if self.last_frame_age_ms >= stall_ms / 2.0:
            return PALETTE["warn"]
        return PALETTE["text"]

    def detail_text(self) -> str:
        """Secondary line: role/position, or why the camera is not there."""
        if self.disabled_reason:
            return f"disabled: {self.disabled_reason}"
        if not self.present:
            return "not reported by engine"
        parts = [part for part in (self.position, self.role) if part]
        location = " ".join(parts) if parts else "-"
        state = self.state or "?"
        segment = DASH if self.segment is None else str(self.segment)
        return f"{location} · {state} · seg {segment}"


def camera_ids_from_status(status: Mapping[str, Any]) -> list[str]:
    """Camera ids present in a status frame, in a stable order.

    Args:
        status: A status document.

    Returns:
        Sorted camera ids, empty for an idle engine.
    """
    cameras = status.get("cameras")
    if not isinstance(cameras, Mapping):
        return []
    return sorted(str(key) for key in cameras)


def camera_tile_state(status: Mapping[str, Any], camera_id: str) -> CameraTileState:
    """Project one camera out of a status document into tile state.

    Handles three shapes the engine legitimately produces: a full camera entry
    while recording, no ``cameras`` key at all (a truncated or very early
    frame), and a ``cameras`` map that simply does not contain this id (idle
    engine, or a camera the engine disabled and dropped).

    Args:
        status: A status document from ``status()`` or a ``status`` frame.
        camera_id: The configured camera id this tile is bound to.

    Returns:
        Tile state; ``present`` is ``False`` whenever the camera is not in the
        frame, and every measurement is then ``None``.
    """
    cameras = status.get("cameras")
    entry = cameras.get(camera_id) if isinstance(cameras, Mapping) else None
    if not isinstance(entry, Mapping):
        return CameraTileState(camera_id=camera_id, present=False)

    sync = status.get("sync")
    offsets = sync.get("per_camera_median_offset_us") if isinstance(sync, Mapping) else None
    offset = offsets.get(camera_id) if isinstance(offsets, Mapping) else None

    return CameraTileState(
        camera_id=camera_id,
        present=True,
        state=entry.get("state"),
        health=entry.get("health"),
        fps_1s=_as_float(entry.get("fps_1s")),
        fps_60s=_as_float(entry.get("fps_60s")),
        drops_total=_as_int(entry.get("drops_total")),
        drops_60s=_as_int(entry.get("drops_60s")),
        offset_us=_as_float(offset),
        last_frame_age_ms=_as_float(entry.get("last_frame_age_ms")),
        segment=_as_int(entry.get("segment")),
        device=entry.get("device"),
        role=entry.get("role"),
        position=entry.get("position"),
        disabled_reason=entry.get("disabled_reason"),
    )


# ---------------------------------------------------------------- event rows


@dataclass(frozen=True, slots=True)
class EventRow:
    """One row of the event feed, parsed leniently from an ``event`` frame.

    Attributes:
        seq: Engine-lifetime sequence number, unique across every event.
        ts_real_ns: Wall-clock timestamp. Trust it only as far as the clock
            badge says to.
        severity: Parsed severity, or ``None`` for a value this build does not
            know.
        severity_text: The raw severity string, always rendered as sent.
        category: Raw category string.
        camera_id: Attributed camera, or ``None`` for rig-wide events.
        details: Compact ``k=v`` rendering of the detail payload.
    """

    seq: int
    ts_real_ns: int
    severity: Severity | None
    severity_text: str
    category: str
    camera_id: str | None
    details: str

    @property
    def colour(self) -> str:
        """Row colour, muted for a severity this build does not know."""
        return SEVERITY_COLOURS.get(self.severity_text.upper(), PALETTE["muted"])

    @property
    def rank(self) -> int:
        """Ordinal for threshold filtering.

        An unknown severity ranks at :attr:`~blucap.events.Severity.ERROR`, so
        a fault from a newer engine passes a WARN filter instead of vanishing.
        """
        return self.severity.rank if self.severity is not None else Severity.ERROR.rank

    @classmethod
    def from_frame(cls, event: Mapping[str, Any]) -> EventRow:
        """Build a row from the ``event`` object of an event-socket frame.

        Deliberately does not go through :meth:`blucap.events.Event.from_dict`:
        that constructor validates ``Category`` and ``Severity`` against this
        build's enums and raises on anything new, which for a live dashboard
        turns an engine upgrade into a blank feed.

        Args:
            event: The frame's ``event`` object.

        Returns:
            The parsed row.
        """
        severity_text = str(event.get("severity", "INFO"))
        details = event.get("details")
        return cls(
            seq=_as_int(event.get("seq")) or 0,
            ts_real_ns=_as_int(event.get("ts_real_ns")) or 0,
            severity=parse_severity(severity_text),
            severity_text=severity_text,
            category=str(event.get("category", "-")),
            camera_id=event.get("camera_id"),
            details=compact_details(details if isinstance(details, Mapping) else {}),
        )


def compact_details(details: Mapping[str, Any], *, limit: int = 160) -> str:
    """Render an event detail payload as one bounded ``k=v`` line.

    Args:
        details: The event's detail mapping.
        limit: Maximum characters; the payload of a pipeline error can carry a
            multi-line GStreamer debug dump, which must not be allowed to
            stretch a table row across the screen.

    Returns:
        A single line, elided with an ellipsis when it exceeds ``limit``.
    """
    parts: list[str] = []
    for key, value in details.items():
        if key.startswith("_"):
            continue
        if isinstance(value, float):
            rendered = f"{value:.3f}".rstrip("0").rstrip(".")
        elif isinstance(value, (dict, list, tuple)):
            rendered = json.dumps(value, separators=(",", ":"), default=str)
        else:
            rendered = str(value)
        rendered = " ".join(rendered.split())
        parts.append(f"{key}={rendered}")
    line = " ".join(parts)
    return line if len(line) <= limit else line[: limit - 1] + "…"


# ------------------------------------------------------------- header blocks


@dataclass(frozen=True, slots=True)
class EngineState:
    """The ``engine`` block, reduced to what the header shows."""

    state: str
    version: str
    mode: str
    uptime_s: float | None
    pid: int | None
    health: str

    @property
    def health_colour(self) -> str:
        """Colour for the engine health chip."""
        return _colour_for_health(self.health)

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> EngineState:
        """Extract the engine block, tolerating its absence."""
        block = status.get("engine")
        block = block if isinstance(block, Mapping) else {}
        return cls(
            state=str(block.get("state", "unknown")),
            version=str(block.get("version", "?")),
            mode=str(block.get("mode", "?")),
            uptime_s=_as_float(block.get("uptime_s")),
            pid=_as_int(block.get("pid")),
            health=str(block.get("health", "UNKNOWN")),
        )

    def summary(self) -> str:
        """One-line header text."""
        uptime = DASH if self.uptime_s is None else _human_duration(self.uptime_s)
        return f"engine {self.state} · {self.mode} · v{self.version} · up {uptime}"


@dataclass(frozen=True, slots=True)
class SessionState:
    """The ``session`` block. Drives the START/STOP button states."""

    recording: bool
    session_id: str | None
    started_iso: str | None
    note: str | None
    segments: int
    path: str | None

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> SessionState:
        """Extract the session block, tolerating its absence."""
        block = status.get("session")
        block = block if isinstance(block, Mapping) else {}
        return cls(
            recording=bool(block.get("recording")),
            session_id=block.get("session_id"),
            started_iso=block.get("started_iso"),
            note=block.get("note"),
            segments=_as_int(block.get("segments")) or 0,
            path=block.get("path"),
        )

    def summary(self) -> str:
        """One-line session description for the controls panel."""
        if not self.recording:
            return "idle · no session recording"
        note = f" · note: {self.note}" if self.note else ""
        return f"RECORDING {self.session_id} · {self.segments} segments{note}"


@dataclass(frozen=True, slots=True)
class DiskState:
    """The ``disk`` block, plus the fraction the gauge fills.

    Attributes:
        free_gb: Free space on the storage root.
        est_minutes_left: Engine's own estimate at the configured bitrate, or
            ``None`` when it cannot be computed.
        level: ``ok`` / ``warn`` / ``critical`` from the disk watchdog.
        warn_free_gb: Threshold at which the engine warns.
        autostop_free_gb: Threshold at which the engine stops the session.
        min_free_gb: Threshold below which it refuses to start.
    """

    free_gb: float | None
    est_minutes_left: float | None
    level: str
    warn_free_gb: float | None
    autostop_free_gb: float | None
    min_free_gb: float | None

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> DiskState:
        """Extract the disk block, tolerating its absence."""
        block = status.get("disk")
        block = block if isinstance(block, Mapping) else {}
        return cls(
            free_gb=_as_float(block.get("free_gb")),
            est_minutes_left=_as_float(block.get("est_minutes_left")),
            level=str(block.get("level", "unknown")),
            warn_free_gb=_as_float(block.get("warn_free_gb")),
            autostop_free_gb=_as_float(block.get("autostop_free_gb")),
            min_free_gb=_as_float(block.get("min_free_gb")),
        )

    @property
    def colour(self) -> str:
        """Colour for the gauge bar, from the engine's own level."""
        return _colour_for_level(self.level)

    def fill_fraction(self) -> float:
        """How full the gauge bar is drawn, in ``[0, 1]``.

        Scaled against the warn threshold rather than total disk size: what the
        operator needs to see is headroom above the point where the engine
        starts complaining, and on a 1 TB rig a percent-of-disk bar would sit
        pinned at "fine" until minutes before an autostop.
        """
        if self.free_gb is None:
            return 0.0
        ceiling = (self.warn_free_gb or 0.0) * 4.0
        if ceiling <= 0.0:
            return 1.0
        return max(0.0, min(1.0, self.free_gb / ceiling))

    def free_text(self) -> str:
        """Free space label."""
        return f"{fmt_optional(self.free_gb, '.1f')} GB free"

    def remaining_text(self) -> str:
        """Time-remaining label from the engine's estimate."""
        if self.est_minutes_left is None:
            return f"{DASH} remaining (no write-rate estimate)"
        return f"{_human_minutes(self.est_minutes_left)} remaining"


@dataclass(frozen=True, slots=True)
class ThermalZone:
    """One thermal zone and its verdict against the configured thresholds."""

    name: str
    celsius: float
    warn_c: float | None
    critical_c: float | None

    @property
    def colour(self) -> str:
        """Colour from this zone's own temperature, not the rig-wide level."""
        if self.critical_c is not None and self.celsius >= self.critical_c:
            return PALETTE["failed"]
        if self.warn_c is not None and self.celsius >= self.warn_c:
            return PALETTE["warn"]
        return PALETTE["ok"]


@dataclass(frozen=True, slots=True)
class ThermalState:
    """The ``thermal`` block: every zone plus the hottest one."""

    zones: tuple[ThermalZone, ...]
    warn_c: float | None
    critical_c: float | None
    level: str

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> ThermalState:
        """Extract the thermal block, tolerating its absence or emptiness."""
        block = status.get("thermal")
        block = block if isinstance(block, Mapping) else {}
        warn_c = _as_float(block.get("warn_c"))
        critical_c = _as_float(block.get("critical_c"))
        raw = block.get("zones")
        zones: list[ThermalZone] = []
        if isinstance(raw, Mapping):
            for name, value in sorted(raw.items()):
                celsius = _as_float(value)
                if celsius is None:
                    continue
                zones.append(ThermalZone(str(name), celsius, warn_c, critical_c))
        return cls(
            zones=tuple(zones),
            warn_c=warn_c,
            critical_c=critical_c,
            level=str(block.get("level", "unknown")),
        )

    @property
    def hottest(self) -> ThermalZone | None:
        """The zone closest to the thresholds, highlighted in the strip."""
        return max(self.zones, key=lambda zone: zone.celsius) if self.zones else None

    def threshold_text(self) -> str:
        """Label stating the thresholds the zones are judged against."""
        return (
            f"warn {fmt_optional(self.warn_c, '.0f')} °C · "
            f"critical {fmt_optional(self.critical_c, '.0f')} °C"
        )


@dataclass(frozen=True, slots=True)
class SystemState:
    """The ``system`` block: SoC utilisation and memory.

    ``encoder_util_pct`` and ``emc_util_pct`` are **always** ``None`` on this
    platform. ``tegrastats`` on L4T R39.2.0 emits no NVENC or EMC field at all,
    verified while six hardware encoders were actively running, so the engine
    has nothing to report and honestly says so instead of guessing. Every
    accessor below therefore renders them as :data:`DASH`, and
    :data:`ENCODER_UNAVAILABLE_NOTE` is shown wherever an encoder chart would
    otherwise go. A dashboard that drew ``0 %`` there would tell an operator
    the encoders were idle while they were saturated.
    """

    cpu_util_pct: float | None
    gpu_util_pct: float | None
    encoder_util_pct: float | None
    emc_util_pct: float | None
    ram_used_mb: float | None
    ram_total_mb: float | None
    metrics_provider: str
    metrics_degraded: bool

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> SystemState:
        """Extract the system block, tolerating its absence."""
        block = status.get("system")
        block = block if isinstance(block, Mapping) else {}
        return cls(
            cpu_util_pct=_as_float(block.get("cpu_util_pct")),
            gpu_util_pct=_as_float(block.get("gpu_util_pct")),
            encoder_util_pct=_as_float(block.get("encoder_util_pct")),
            emc_util_pct=_as_float(block.get("emc_util_pct")),
            ram_used_mb=_as_float(block.get("ram_used_mb")),
            ram_total_mb=_as_float(block.get("ram_total_mb")),
            metrics_provider=str(block.get("metrics_provider") or "unknown"),
            metrics_degraded=bool(block.get("metrics_degraded")),
        )

    def cpu_text(self) -> str:
        """CPU utilisation, or a dash."""
        return f"{fmt_optional(self.cpu_util_pct, '.0f')}%" if self.cpu_util_pct is not None else DASH

    def gpu_text(self) -> str:
        """GPU utilisation, or a dash."""
        return f"{fmt_optional(self.gpu_util_pct, '.0f')}%" if self.gpu_util_pct is not None else DASH

    def encoder_text(self) -> str:
        """NVENC utilisation. Always a dash on L4T R39 -- see the class docstring."""
        return f"{self.encoder_util_pct:.0f}%" if self.encoder_util_pct is not None else DASH

    def emc_text(self) -> str:
        """EMC utilisation. Always a dash on L4T R39 -- see the class docstring."""
        return f"{self.emc_util_pct:.0f}%" if self.emc_util_pct is not None else DASH

    def ram_text(self) -> str:
        """Used/total RAM in GB, or a dash if either half is unmeasured."""
        if self.ram_used_mb is None or self.ram_total_mb is None:
            return DASH
        return f"{self.ram_used_mb / 1024.0:.1f}/{self.ram_total_mb / 1024.0:.1f} GB"

    def provider_text(self) -> str:
        """Which metrics provider produced these numbers, and whether degraded."""
        suffix = " (degraded)" if self.metrics_degraded else ""
        return f"via {self.metrics_provider}{suffix}"


#: Shown wherever an encoder-utilisation chart would go. Stating the platform
#: limitation is more useful to an operator than an empty chart, and far more
#: useful than a fabricated one.
ENCODER_UNAVAILABLE_NOTE: Final[str] = (
    "encoder utilisation not reported by tegrastats on L4T R39 — showing CPU instead"
)


@dataclass(frozen=True, slots=True)
class ClockState:
    """The ``clock`` block, reduced to a badge.

    This badge answers one operator question: how far can I trust the absolute
    timestamps in this recording? Inter-camera synchronisation is measured on
    CLOCK_MONOTONIC and is unaffected by any of this, but the wall-clock
    timestamps used to align a session against external logs are only as good
    as ``trust`` says.
    """

    synchronized: bool
    trust: str
    offset_s: float | None
    offset_available: bool
    source: str
    provider: str

    @classmethod
    def from_status(cls, status: Mapping[str, Any]) -> ClockState:
        """Extract the clock block, tolerating its absence."""
        block = status.get("clock")
        block = block if isinstance(block, Mapping) else {}
        return cls(
            synchronized=bool(block.get("synchronized")),
            trust=str(block.get("trust", "unknown")),
            offset_s=_as_float(block.get("offset_s")),
            offset_available=bool(block.get("offset_available")),
            source=str(block.get("source") or "unknown"),
            provider=str(block.get("provider") or "unknown"),
        )

    @property
    def colour(self) -> str:
        """Green only when the clock is actually synchronised."""
        if not self.synchronized:
            return PALETTE["failed"]
        return PALETTE["ok"] if self.offset_available else PALETTE["warn"]

    def headline(self) -> str:
        """Badge headline: the verdict and the trust level."""
        state = "CLOCK SYNCED" if self.synchronized else "CLOCK UNSYNCED"
        return f"{state} · trust: {self.trust}"

    def detail(self) -> str:
        """Badge subtext: the measured offset and where it came from."""
        if self.offset_available and self.offset_s is not None:
            offset = f"offset {self.offset_s * 1000.0:+.2f} ms"
        else:
            offset = f"offset {DASH} (not reported)"
        return f"{offset} · {self.source} via {self.provider}"


@dataclass(frozen=True, slots=True)
class SensorTileState:
    """One serial sensor, reduced to a tile.

    This exists because of a specific failure mode. A GNSS receiver with no
    satellite fix is indistinguishable, on every other panel, from a healthy
    one: the disk gauge is green, the thermals are green, the clock badge says
    SYNCED, and the operator pulls away having recorded a drive with no
    position at all. The same is true of an IMU whose cable has worked loose.

    The tile therefore leads with the two facts that can be wrong while
    everything else looks right -- is it still delivering samples, and does the
    GNSS actually have a fix.

    Attributes:
        sensor_id: Logical sensor.
        kind: ``imu`` or ``gnss``, inferred from whether a fix is reported.
        rate_hz: Recent sample rate, ``None`` when not yet measurable.
        samples: Samples recorded this session.
        counter_gaps: Samples the device itself says it never delivered.
        age_ms: Milliseconds since the last sample.
        drift_ppm: Device clock rate against CLOCK_MONOTONIC, ``None`` until
            the fit converges.
        residual_p95_ms: How well an individual sample can be dated.
        converged: Whether the clock fit is usable yet.
        fix_name: GNSS fix type, ``None`` for an IMU.
        num_sv: Satellites used, ``None`` for an IMU.
        stalled: No sample for longer than a generous multiple of the period.
    """

    sensor_id: str
    kind: str
    rate_hz: float | None
    samples: int
    counter_gaps: int
    age_ms: float | None
    drift_ppm: float | None
    residual_p95_ms: float | None
    converged: bool
    fix_name: str | None
    num_sv: int | None
    stalled: bool

    @classmethod
    def from_status(cls, sensor_id: str, block: Mapping[str, Any]) -> SensorTileState:
        """Build a tile from one entry of the status ``sensors`` map."""
        fit = block.get("time_fit")
        fit = fit if isinstance(fit, Mapping) else {}
        residual = _as_float(fit.get("residual_p95_ns"))
        age = _as_float(block.get("last_sample_age_ms"))
        is_gnss = block.get("fix_name") is not None
        return cls(
            sensor_id=sensor_id,
            kind="gnss" if is_gnss else "imu",
            rate_hz=_as_float(block.get("rate_hz")),
            samples=int(block.get("samples") or 0),
            counter_gaps=int(block.get("counter_gaps") or 0),
            age_ms=age,
            drift_ppm=_as_float(fit.get("drift_ppm")),
            residual_p95_ms=residual / 1e6 if residual is not None else None,
            converged=bool(fit.get("converged")),
            fix_name=block.get("fix_name"),
            num_sv=int(block["num_sv"]) if block.get("num_sv") is not None else None,
            # 3 s of silence is many periods for either device and well clear of
            # normal scheduling jitter, so this cannot flicker.
            stalled=age is not None and age > 3000.0,
        )

    @property
    def has_fix(self) -> bool:
        """Whether a GNSS receiver currently has a usable position."""
        return self.kind == "gnss" and self.fix_name not in (None, "none", "time-only")

    @property
    def colour(self) -> str:
        """Red when silent, amber when degraded, green only when truly healthy.

        A GNSS without a fix is amber, not green: it is working correctly and
        recording nothing useful, which is exactly the state that must not look
        like success.
        """
        if self.stalled or self.samples == 0:
            return PALETTE["failed"]
        if self.counter_gaps or (self.kind == "gnss" and not self.has_fix):
            return PALETTE["warn"]
        if not self.converged:
            return PALETTE["warn"]
        return PALETTE["ok"]

    def headline(self) -> str:
        """Tile headline: the sensor and the one fact that can be silently wrong."""
        if self.stalled:
            return f"{self.sensor_id} · NO DATA"
        rate = f"{fmt_optional(self.rate_hz, '.1f')} Hz"
        if self.kind == "gnss":
            fix = self.fix_name or "unknown"
            sats = fmt_optional(self.num_sv, "d")
            return f"{self.sensor_id} · {rate} · fix {fix} ({sats} sv)"
        return f"{self.sensor_id} · {rate}"

    def detail(self) -> str:
        """Tile subtext: sample count, losses and how well samples are dated."""
        gaps = f"{self.counter_gaps} gap(s)" if self.counter_gaps else "no gaps"
        if not self.converged:
            timing = "clock fit not converged"
        else:
            # fmt_optional takes a format SPEC, not a str.format template: a
            # template raises inside format() and is silently swallowed back to
            # str(value), which drops the units and the precision.
            drift = f"{fmt_optional(self.drift_ppm, '+.1f')} ppm"
            residual = f"{fmt_optional(self.residual_p95_ms, '.2f')} ms"
            timing = f"drift {drift} · sample p95 {residual}"
        return f"{self.samples} samples · {gaps} · {timing}"


def sensor_tiles_from_status(status: Mapping[str, Any]) -> list[SensorTileState]:
    """Build a tile per sensor, tolerating the block's absence.

    Returns an empty list for a camera-only rig, which is what keeps the panel
    out of the layout entirely rather than showing an empty box.
    """
    block = status.get("sensors")
    if not isinstance(block, Mapping):
        return []
    return [
        SensorTileState.from_status(sensor_id, item)
        for sensor_id, item in sorted(block.items())
        if isinstance(item, Mapping)
    ]


def _human_duration(seconds: float) -> str:
    """Render a duration compactly (``3h07m``, ``12m30s``)."""
    total = int(max(0.0, seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _human_minutes(minutes: float) -> str:
    """Render a minute count as ``Nd``, ``NhMMm`` or ``Nm``."""
    if minutes >= 1440.0:
        return f"{minutes / 1440.0:.1f} d"
    if minutes >= 60.0:
        hours, rest = divmod(int(minutes), 60)
        return f"{hours}h{rest:02d}m"
    return f"{minutes:.0f}m"


# ------------------------------------------------------------- sparkline data


@dataclass(frozen=True, slots=True)
class SparkPoint:
    """One charted sample.

    Attributes:
        ts_mono_ns: CLOCK_MONOTONIC timestamp from the engine. Monotonic on
            purpose -- an NTP step mid-shift would otherwise fold or freeze the
            chart, and this dashboard exists partly to observe clock problems.
        value: The charted value.
        estimated: ``True`` for points reconstructed from the metrics ring
            rather than read from a live status frame. Drawn dashed, because a
            reconstruction and a measurement should not look identical.
    """

    ts_mono_ns: int
    value: float
    estimated: bool = False


class SparklineSeries:
    """A time-windowed ring of chart points.

    Ageing is done against the newest point's own timestamp rather than a wall
    clock read at paint time. That keeps the buffer deterministic (and so
    testable), and means a stalled engine leaves the last known window on
    screen instead of silently emptying the chart -- which is what an operator
    needs to see when the engine stops sending.

    Attributes:
        window_s: How much history to retain.
        label: Human name used by the widget.
        unit: Unit suffix used by the widget.
    """

    def __init__(
        self,
        *,
        window_s: float = SPARKLINE_WINDOW_S,
        max_points: int = _SPARKLINE_MAX_POINTS,
        label: str = "",
        unit: str = "",
    ) -> None:
        """Create an empty series.

        Args:
            window_s: Retention window in seconds.
            max_points: Hard cap on stored points, independent of the window.
            label: Human name for the widget.
            unit: Unit suffix for the widget.
        """
        self.window_s = window_s
        self.label = label
        self.unit = unit
        self._max_points = max_points
        self._points: deque[SparkPoint] = deque()

    def __len__(self) -> int:
        """Number of retained points."""
        return len(self._points)

    @property
    def points(self) -> tuple[SparkPoint, ...]:
        """The retained points, oldest first."""
        return tuple(self._points)

    def clear(self) -> None:
        """Drop every point (used when the engine connection is replaced)."""
        self._points.clear()

    def append(self, ts_mono_ns: int, value: float | None, *, estimated: bool = False) -> None:
        """Add one point, ignoring ``None``.

        A ``None`` value means the metric was not measured for that sample.
        Charting it as zero would invent data, and interpolating across it
        would hide the gap, so the sample is simply not plotted.

        Args:
            ts_mono_ns: Engine CLOCK_MONOTONIC timestamp.
            value: The measurement, or ``None`` when unavailable.
            estimated: Mark the point as reconstructed rather than measured.
        """
        if value is None:
            return
        number = _as_float(value)
        if number is None:
            return
        self._points.append(SparkPoint(int(ts_mono_ns), number, estimated))
        self._prune()

    def seed(self, points: Iterable[tuple[int, float]]) -> None:
        """Prepend historical points from the engine's metrics ring.

        Only points older than everything already held are taken, so a seed
        that races a live status frame cannot duplicate or reorder it.

        Args:
            points: ``(ts_mono_ns, value)`` pairs, any order.
        """
        oldest_live = self._points[0].ts_mono_ns if self._points else None
        seeded = [
            SparkPoint(int(ts), float(value), estimated=True)
            for ts, value in points
            if oldest_live is None or int(ts) < oldest_live
        ]
        if not seeded:
            return
        seeded.sort(key=lambda point: point.ts_mono_ns)
        merged = deque(seeded)
        merged.extend(self._points)
        self._points = merged
        self._prune()

    def _prune(self) -> None:
        """Drop points outside the window and above the hard cap."""
        if not self._points:
            return
        cutoff = self._points[-1].ts_mono_ns - int(self.window_s * 1e9)
        while self._points and self._points[0].ts_mono_ns < cutoff:
            self._points.popleft()
        while len(self._points) > self._max_points:
            self._points.popleft()

    def value_range(self) -> tuple[float, float]:
        """``(minimum, maximum)`` of the retained values, ``(0, 0)`` if empty."""
        if not self._points:
            return (0.0, 0.0)
        values = [point.value for point in self._points]
        return (min(values), max(values))

    def latest(self) -> SparkPoint | None:
        """The newest point, or ``None``."""
        return self._points[-1] if self._points else None

    def span_s(self) -> float:
        """Seconds between the oldest and newest retained point."""
        if len(self._points) < 2:
            return 0.0
        return (self._points[-1].ts_mono_ns - self._points[0].ts_mono_ns) / 1e9


def spread_from_ring(samples: Sequence[Mapping[str, Any]]) -> list[tuple[int, float]]:
    """Reconstruct inter-camera spread history from the metrics ring.

    The ring stores what ``metrics.jsonl`` stores: each camera's *median*
    signed offset within the trigger slot (``per_camera.<id>.spread_us_last``).
    It does not store the tick's ``max_spread_us``. The best reconstruction is
    therefore the max-minus-min of those medians, which is a **lower bound** on
    the worst spread the engine actually saw -- medians smooth away exactly the
    outlier slots that drive the maximum.

    Points produced here are marked ``estimated`` by the caller and drawn
    dashed for that reason; live status frames carry the exact
    ``sync.max_spread_us`` and are drawn solid.

    Args:
        samples: The ``metrics_window`` result, oldest first.

    Returns:
        ``(ts_mono_ns, spread_us)`` pairs for the samples where at least two
        cameras reported an offset.
    """
    series: list[tuple[int, float]] = []
    for sample in samples:
        timestamp = _as_int(sample.get("ts_mono_ns"))
        per_camera = sample.get("per_camera")
        if timestamp is None or not isinstance(per_camera, Mapping):
            continue
        offsets = [
            offset
            for entry in per_camera.values()
            if isinstance(entry, Mapping)
            and (offset := _as_float(entry.get("spread_us_last"))) is not None
        ]
        if len(offsets) < 2:
            continue
        series.append((timestamp, max(offsets) - min(offsets)))
    return series


def cpu_from_ring(samples: Sequence[Mapping[str, Any]]) -> list[tuple[int, float]]:
    """Extract CPU utilisation history from the metrics ring.

    Args:
        samples: The ``metrics_window`` result, oldest first.

    Returns:
        ``(ts_mono_ns, cpu_util_pct)`` pairs, skipping samples taken before the
        metrics provider had produced a reading.
    """
    series: list[tuple[int, float]] = []
    for sample in samples:
        timestamp = _as_int(sample.get("ts_mono_ns"))
        value = _as_float(sample.get("cpu_util_pct"))
        if timestamp is None or value is None:
            continue
        series.append((timestamp, value))
    return series


# --------------------------------------------------------------- reconnection


@dataclass
class ReconnectBackoff:
    """Exponential backoff for the event-socket reader.

    The engine may be stopped for a whole shift change, and the GUI must sit
    there retrying without burning a core: attempting a connection to a Unix
    socket fails in microseconds, so an unbacked-off retry loop is a busy loop.
    Delay grows from :attr:`initial` to :attr:`maximum` and resets the moment a
    connection succeeds.

    Jitter is applied on top. With one client it changes little, but a rig
    where the GUI, a CLI ``status --watch`` and a monitoring script all
    reconnect after an engine restart should not have them arrive in lockstep.

    Attributes:
        initial: First delay in seconds.
        factor: Multiplier per failed attempt.
        maximum: Ceiling for the un-jittered delay.
        jitter: Maximum fraction added on top of the delay.
        rng: Source of randomness in ``[0, 1)``; injectable so tests are exact.
    """

    initial: float = 0.5
    factor: float = 2.0
    maximum: float = 10.0
    jitter: float = 0.1
    rng: Callable[[], float] = field(default=random.random, repr=False)
    attempts: int = field(default=0, init=False)

    def next_delay(self) -> float:
        """Return the delay before the next attempt and count the attempt.

        Returns:
            Seconds to wait, in ``[initial, maximum * (1 + jitter)]``.
        """
        base = min(self.initial * (self.factor**self.attempts), self.maximum)
        self.attempts += 1
        return base * (1.0 + self.jitter * self.rng())

    def reset(self) -> None:
        """Forget previous failures after a successful connection."""
        self.attempts = 0
