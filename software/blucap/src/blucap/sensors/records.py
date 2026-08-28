"""Row types for the sensor sidecars.

Mirrors :mod:`blucap.sidecar`: one frozen record per sample, an explicit column
tuple that downstream tooling depends on, and a reader that tolerates a
truncated final row because a session interrupted by power loss will always
have one.

What is stored, and what deliberately is not
--------------------------------------------
Every row carries the **raw device counter** and **both arrival clocks**, and no
derived time. The clock fit in :mod:`blucap.sensors.timefit` is published
separately as a time series keyed by ``fit_epoch``.

Writing the online fit's output into the per-sample record would bake in
whatever the estimate happened to be worth at that instant, irreversibly --
including during the first twenty seconds when it has not converged at all. As
separate artefacts, a consumer can apply the best *final* fit, or a better
estimator invented years later, to data already on disk. This is the same
reasoning that makes :mod:`blucap.sidecar` store ``pts_ns``, ``mono_ns`` and
``real_ns`` rather than one reconciled timestamp.

``fit_epoch`` appears on every row so that a consumer applying a fit
retroactively can never apply one from across a device reset.

Absent is not zero
------------------
Optional columns are written as the empty string when the device was not
configured to emit them. A zero acceleration is a physically meaningful
reading; an empty cell is unambiguously "not present". The column set is fixed
rather than varying with configuration, because a variable header would break
every reader, and the manifest records which optional groups were enabled so
nobody has to infer it from emptiness.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Iterator

__all__ = [
    "IMU_COLUMNS",
    "GNSS_COLUMNS",
    "ImuRow",
    "GnssRow",
    "imu_sidecar_filename",
    "gnss_sidecar_filename",
    "raw_stream_filename",
    "read_imu_sidecar",
    "read_gnss_sidecar",
]

#: Column order of every IMU sidecar. Downstream tooling relies on this exact
#: header, so append new columns at the end only.
IMU_COLUMNS: Final[tuple[str, ...]] = (
    "seq",
    "fit_epoch",
    "dev_ticks",
    "packet_counter",
    "mono_ns",
    "real_ns",
    "ax_ms2",
    "ay_ms2",
    "az_ms2",
    "gx_rads",
    "gy_rads",
    "gz_rads",
    "status_word",
    "temp_c",
    "mx_au",
    "my_au",
    "mz_au",
    "qw",
    "qx",
    "qy",
    "qz",
)

#: Column order of every GNSS sidecar. Append only.
GNSS_COLUMNS: Final[tuple[str, ...]] = (
    "seq",
    "fit_epoch",
    "itow_ms",
    "itow_unwrapped_ms",
    "mono_ns",
    "real_ns",
    "fix_type",
    "fix_ok",
    "carrier_solution",
    "num_sv",
    "lat_deg",
    "lon_deg",
    "height_m",
    "hmsl_m",
    "h_acc_m",
    "v_acc_m",
    "vel_n_ms",
    "vel_e_ms",
    "vel_d_ms",
    "ground_speed_ms",
    "heading_deg",
    "pdop",
    "time_accuracy_ns",
    "utc_ns",
    "leap_seconds",
)


def _cell(value: Any) -> Any:
    """Render an optional value: ``None`` becomes an empty cell, never ``0``."""
    return "" if value is None else value


@dataclass(frozen=True, slots=True)
class ImuRow:
    """One IMU sample as written to disk.

    Attributes:
        seq: Engine-assigned index from 0 for the session. Counts *received*
            samples, so compare it against ``packet_counter`` to see losses.
        fit_epoch: Which continuous stretch of device counter this belongs to.
        dev_ticks: Unwrapped ``SampleTimeFine`` in 10 kHz ticks.
        packet_counter: Raw device sequence counter, still wrapped at 16 bits.
        mono_ns: ``CLOCK_MONOTONIC`` when the bytes were read. Authoritative
            for alignment against the cameras.
        real_ns: ``CLOCK_REALTIME`` at the same instant.
    """

    seq: int
    fit_epoch: int
    dev_ticks: int
    packet_counter: int | None
    mono_ns: int
    real_ns: int
    accel_ms2: tuple[float, float, float] | None
    gyro_rads: tuple[float, float, float] | None
    status_word: int | None
    temperature_c: float | None
    mag_au: tuple[float, float, float] | None
    quaternion: tuple[float, float, float, float] | None

    def as_row(self) -> tuple[Any, ...]:
        """Values in :data:`IMU_COLUMNS` order."""
        a = self.accel_ms2 or (None, None, None)
        g = self.gyro_rads or (None, None, None)
        m = self.mag_au or (None, None, None)
        q = self.quaternion or (None, None, None, None)
        return (
            self.seq, self.fit_epoch, self.dev_ticks, _cell(self.packet_counter),
            self.mono_ns, self.real_ns,
            _cell(a[0]), _cell(a[1]), _cell(a[2]),
            _cell(g[0]), _cell(g[1]), _cell(g[2]),
            _cell(self.status_word), _cell(self.temperature_c),
            _cell(m[0]), _cell(m[1]), _cell(m[2]),
            _cell(q[0]), _cell(q[1]), _cell(q[2]), _cell(q[3]),
        )


@dataclass(frozen=True, slots=True)
class GnssRow:
    """One GNSS navigation solution as written to disk.

    Attributes:
        itow_ms: Raw GPS time of week, still wrapped at end of week.
        itow_unwrapped_ms: Continuous within a :attr:`fit_epoch`.
        utc_ns: Receiver UTC, or ``None`` when it had not fully resolved time.
            Never defaulted: an unresolved clock that silently reads as a
            plausible date is far more dangerous than an explicit absence.
        leap_seconds: Current GPS-UTC offset as reported by the receiver, or
            ``None``. Never hard-coded.
    """

    seq: int
    fit_epoch: int
    itow_ms: int
    itow_unwrapped_ms: int
    mono_ns: int
    real_ns: int
    fix_type: int
    fix_ok: bool
    carrier_solution: int
    num_sv: int
    lat_deg: float | None
    lon_deg: float | None
    height_m: float | None
    hmsl_m: float | None
    h_acc_m: float
    v_acc_m: float
    vel_n_ms: float
    vel_e_ms: float
    vel_d_ms: float
    ground_speed_ms: float
    heading_deg: float | None
    pdop: float
    time_accuracy_ns: int
    utc_ns: int | None
    leap_seconds: int | None

    def as_row(self) -> tuple[Any, ...]:
        """Values in :data:`GNSS_COLUMNS` order."""
        return (
            self.seq, self.fit_epoch, self.itow_ms, self.itow_unwrapped_ms,
            self.mono_ns, self.real_ns, self.fix_type, int(self.fix_ok),
            self.carrier_solution, self.num_sv,
            _cell(self.lat_deg), _cell(self.lon_deg), _cell(self.height_m), _cell(self.hmsl_m),
            self.h_acc_m, self.v_acc_m,
            self.vel_n_ms, self.vel_e_ms, self.vel_d_ms, self.ground_speed_ms,
            _cell(self.heading_deg), self.pdop, self.time_accuracy_ns,
            _cell(self.utc_ns), _cell(self.leap_seconds),
        )


def imu_sidecar_filename(sensor_id: str, segment_index: int) -> str:
    """``imu_<sensor>_<seg>.csv``, segment zero-padded to five digits.

    Deliberately not ``frames_*``: :func:`blucap.reports.verify._recount_from_sidecars`
    globs that prefix and would recount an IMU as a camera.
    """
    return f"imu_{sensor_id}_{segment_index:05d}.csv"


def gnss_sidecar_filename(sensor_id: str, segment_index: int) -> str:
    """``gnss_<sensor>_<seg>.csv``, segment zero-padded to five digits."""
    return f"gnss_{sensor_id}_{segment_index:05d}.csv"


def raw_stream_filename(sensor_id: str, segment_index: int, suffix: str) -> str:
    """``<sensor>_<seg>.<suffix>`` for the verbatim inbound byte log."""
    return f"{sensor_id}_{segment_index:05d}.{suffix}"


def _read_rows(path: Path, columns: tuple[str, ...]) -> Iterator[dict[str, str]]:
    """Yield validated rows, skipping a truncated tail.

    Args:
        path: Sidecar to read.
        columns: Expected header.

    Yields:
        One dict per intact row.

    Raises:
        ValueError: If the header does not match ``columns`` -- that is a
            format mismatch, not a truncation, and must not be papered over.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return
        if tuple(header) != columns:
            raise ValueError(f"{path.name}: unexpected header {header!r}")
        for row in reader:
            # A partial final row is expected after an unclean stop.
            if len(row) != len(columns):
                continue
            yield dict(zip(columns, row))


def read_imu_sidecar(path: Path) -> list[dict[str, str]]:
    """Read an IMU sidecar. See :func:`_read_rows` for truncation handling."""
    return list(_read_rows(path, IMU_COLUMNS))


def read_gnss_sidecar(path: Path) -> list[dict[str, str]]:
    """Read a GNSS sidecar. See :func:`_read_rows` for truncation handling."""
    return list(_read_rows(path, GNSS_COLUMNS))
