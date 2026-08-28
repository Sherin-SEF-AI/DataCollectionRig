"""Per-sensor state owned by the asyncio loop.

The analogue of :class:`blucap.engine.camera.CameraRuntime`: it owns the
writers, the clock fit and every counter, and it is the only thing that turns a
:class:`~blucap.sensors.reader.SensorBatch` into bytes on disk. The reader
thread never touches any of it.

Counter unwrapping lives here rather than in the framer or the fitter because
it is the only layer that holds cross-sample state. ``SampleTimeFine`` is a
uint32 at 10 kHz and wraps every 4.97 days; ``PacketCounter`` is a uint16 and
wraps every 655 s at 100 Hz, so a session of any length will see several. A
wrap is detected by a backwards jump of more than half the modulus, which
tolerates out-of-order-looking jitter without inventing false wraps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from blucap.sensors import ublox, xsens
from blucap.sensors.reader import SensorBatch
from blucap.sensors.records import (
    GNSS_COLUMNS,
    IMU_COLUMNS,
    GnssRow,
    ImuRow,
    gnss_sidecar_filename,
    imu_sidecar_filename,
)
from blucap.sensors.timefit import CounterFit, TimeFit
from blucap.sensors.writers import RawStreamWriter, SensorCsvWriter

__all__ = ["SensorRuntime", "ImuRuntime", "GnssRuntime"]

#: ``iTOW`` is milliseconds into the GPS week and wraps at end of week.
_ITOW_MODULUS: Final[int] = 604_800_000


def _unwrap(raw: int, previous: int | None, accumulator: int, modulus: int) -> tuple[int, bool]:
    """Extend a wrapping counter.

    Args:
        raw: The wrapped value just received.
        previous: The previous raw value, or ``None`` for the first sample.
        accumulator: Total already added by earlier wraps.
        modulus: Counter modulus.

    Returns:
        ``(new_accumulator, wrapped)``.
    """
    if previous is not None and raw < previous - modulus // 2:
        return accumulator + modulus, True
    return accumulator, False


class SensorRuntime:
    """Shared bookkeeping for one recorded sensor."""

    def __init__(
        self,
        *,
        sensor_id: str,
        directory: Path,
        segment_seconds: int,
        log_raw: bool,
        raw_suffix: str,
        ticks_per_second: int,
        columns: tuple[str, ...],
        namer: Any,
        timebase_window: int = 60,
        timebase_min_samples: int = 20,
    ) -> None:
        self.sensor_id = sensor_id
        self.directory = directory
        self._segment_ns = segment_seconds * 1_000_000_000
        self.csv = SensorCsvWriter(sensor_id, directory, columns=columns, namer=namer)
        self.raw = RawStreamWriter(sensor_id, directory, suffix=raw_suffix) if log_raw else None
        self.fit = CounterFit(
            ticks_per_second=ticks_per_second,
            window_bins=timebase_window,
            min_anchors=timebase_min_samples,
        )

        self.samples_recorded = 0
        self.counter_gaps = 0
        self.counter_wraps = 0
        self.parse_errors = 0
        self.batches = 0
        self.first_mono_ns: int | None = None
        self.last_mono_ns: int | None = None
        self._session_start_mono: int | None = None
        self._segment_index = 0
        self._rate_window: list[int] = []
        self.last_fit: TimeFit | None = None

    # -- timing helpers -----------------------------------------------------

    def _segment_for(self, mono_ns: int) -> int:
        """Segment index for an arrival stamp.

        Rotation is on elapsed wall time from the first sample, deliberately
        independent of the camera segment boundaries -- those are keyframe
        aligned and differ per camera by tens of milliseconds, so binding to one
        would make this file layout depend on that camera's GOP structure.
        """
        if self._session_start_mono is None:
            self._session_start_mono = mono_ns
        return max(0, (mono_ns - self._session_start_mono) // self._segment_ns)

    def rate_hz(self, now_mono_ns: int, window_s: float = 5.0) -> float | None:
        """Recent sample rate, or ``None`` when there is not enough history.

        ``None`` rather than ``0.0``: a sensor that has just started and one
        that has died must not look the same.
        """
        span = int(window_s * 1e9)
        self._rate_window = [t for t in self._rate_window if t > now_mono_ns - span]
        if len(self._rate_window) < 2:
            return None
        elapsed = (self._rate_window[-1] - self._rate_window[0]) / 1e9
        if elapsed <= 0:
            return None
        return (len(self._rate_window) - 1) / elapsed

    def last_sample_age_ms(self, now_mono_ns: int) -> float | None:
        """Milliseconds since the last sample, or ``None`` if none yet."""
        if self.last_mono_ns is None:
            return None
        return (now_mono_ns - self.last_mono_ns) / 1e6

    # -- lifecycle ----------------------------------------------------------

    def evaluate_fit(self) -> TimeFit:
        """Re-fit the clock model and retain the result."""
        self.last_fit = self.fit.evaluate()
        return self.last_fit

    def new_epoch(self) -> None:
        """Start a new fit epoch after a link loss or counter discontinuity."""
        self.fit.reset(new_epoch=True)

    def flush(self) -> None:
        """Flush both writers. Never raises."""
        self.csv.flush()
        if self.raw is not None:
            self.raw.flush()

    def close(self) -> None:
        """Close both writers. Idempotent."""
        self.csv.close()
        if self.raw is not None:
            self.raw.close()

    def stats(self, now_mono_ns: int) -> dict[str, Any]:
        """Status document fragment, shaped like ``CameraRuntime.stats``."""
        fit = self.last_fit
        return {
            "sensor_id": self.sensor_id,
            "samples": self.samples_recorded,
            "rate_hz": self.rate_hz(now_mono_ns),
            "counter_gaps": self.counter_gaps,
            "counter_wraps": self.counter_wraps,
            "parse_errors": self.parse_errors,
            "last_sample_age_ms": self.last_sample_age_ms(now_mono_ns),
            "segment": self._segment_index,
            "fit_epoch": self.fit.fit_epoch,
            "time_fit": fit.to_dict() if fit is not None else None,
        }

    def _note(self, mono_ns: int) -> None:
        if self.first_mono_ns is None:
            self.first_mono_ns = mono_ns
        self.last_mono_ns = mono_ns
        self._rate_window.append(mono_ns)


class ImuRuntime(SensorRuntime):
    """Recorded Xsens IMU."""

    def __init__(self, *, sensor_id: str, directory: Path, segment_seconds: int,
                 log_raw: bool, **kw: Any) -> None:
        super().__init__(
            sensor_id=sensor_id, directory=directory, segment_seconds=segment_seconds,
            log_raw=log_raw, raw_suffix="xbus",
            ticks_per_second=xsens.SAMPLE_TIME_FINE_HZ,
            columns=IMU_COLUMNS, namer=imu_sidecar_filename, **kw,
        )
        self._prev_stf: int | None = None
        self._stf_acc = 0
        self._prev_counter: int | None = None

    def handle(self, batch: SensorBatch) -> None:
        """Record one batch. Never raises into the engine."""
        self.batches += 1
        self.parse_errors += batch.parse_errors
        segment = self._segment_for(batch.mono_ns)
        self._segment_index = segment
        if self.raw is not None and batch.raw:
            self.raw.write(segment, batch.raw)

        for stamped in batch.samples:
            sample = stamped.sample
            if sample.sample_time_fine is None:
                # Without the device counter a sample cannot be timed, and
                # recording it with only an arrival stamp would quietly mix two
                # very different timing qualities in one column.
                self.parse_errors += 1
                continue

            self._stf_acc, wrapped = _unwrap(
                sample.sample_time_fine, self._prev_stf, self._stf_acc,
                xsens.SAMPLE_TIME_FINE_MODULUS,
            )
            if wrapped:
                self.counter_wraps += 1
            self._prev_stf = sample.sample_time_fine
            dev_ticks = self._stf_acc + sample.sample_time_fine

            if sample.packet_counter is not None:
                if self._prev_counter is not None:
                    step = (sample.packet_counter - self._prev_counter) % xsens.PACKET_COUNTER_MODULUS
                    if step != 1:
                        # The device's own account of samples it never
                        # delivered -- the IMU analogue of a v4l2 sequence gap.
                        self.counter_gaps += max(0, step - 1)
                self._prev_counter = sample.packet_counter

            self.fit.add(dev_ticks, stamped.mono_ns)
            row = ImuRow(
                seq=self.samples_recorded,
                fit_epoch=self.fit.fit_epoch,
                dev_ticks=dev_ticks,
                packet_counter=sample.packet_counter,
                mono_ns=stamped.mono_ns,
                real_ns=stamped.real_ns,
                accel_ms2=sample.accel_ms2,
                gyro_rads=sample.gyro_rads,
                status_word=sample.status_word,
                temperature_c=sample.temperature_c,
                mag_au=sample.mag_au,
                quaternion=sample.quaternion,
            )
            self.csv.write(segment, row.as_row(), stamped.mono_ns)
            self.samples_recorded += 1
            self._note(stamped.mono_ns)


class GnssRuntime(SensorRuntime):
    """Recorded u-blox GNSS receiver."""

    def __init__(self, *, sensor_id: str, directory: Path, segment_seconds: int,
                 log_raw: bool, **kw: Any) -> None:
        super().__init__(
            sensor_id=sensor_id, directory=directory, segment_seconds=segment_seconds,
            log_raw=log_raw, raw_suffix="ubx",
            ticks_per_second=1000,  # iTOW is milliseconds
            columns=GNSS_COLUMNS, namer=gnss_sidecar_filename, **kw,
        )
        self._prev_itow: int | None = None
        self._itow_acc = 0
        #: Latest leap-second offset the receiver reported. Never defaulted --
        #: a hard-coded value is wrong the moment the next leap second lands.
        self.leap_seconds: int | None = None
        self.last_fix: Any = None

    def handle(self, batch: SensorBatch) -> None:
        """Record one batch. Never raises into the engine."""
        self.batches += 1
        self.parse_errors += batch.parse_errors
        segment = self._segment_for(batch.mono_ns)
        self._segment_index = segment
        if self.raw is not None and batch.raw:
            self.raw.write(segment, batch.raw)

        for stamped in batch.samples:
            sample = stamped.sample
            if isinstance(sample, ublox.GpsTimeInfo):
                if sample.leap_seconds is not None:
                    self.leap_seconds = sample.leap_seconds
                continue
            if not isinstance(sample, ublox.GnssFix):
                continue

            self._itow_acc, wrapped = _unwrap(
                sample.itow_ms, self._prev_itow, self._itow_acc, _ITOW_MODULUS
            )
            if wrapped:
                self.counter_wraps += 1
            self._prev_itow = sample.itow_ms
            itow_unwrapped = self._itow_acc + sample.itow_ms

            self.fit.add(itow_unwrapped, stamped.mono_ns)
            row = GnssRow(
                seq=self.samples_recorded,
                fit_epoch=self.fit.fit_epoch,
                itow_ms=sample.itow_ms,
                itow_unwrapped_ms=itow_unwrapped,
                mono_ns=stamped.mono_ns,
                real_ns=stamped.real_ns,
                fix_type=sample.fix_type,
                fix_ok=sample.fix_ok,
                carrier_solution=sample.carrier_solution,
                num_sv=sample.num_sv,
                lat_deg=sample.lat_deg,
                lon_deg=sample.lon_deg,
                height_m=sample.height_m,
                hmsl_m=sample.hmsl_m,
                h_acc_m=sample.h_acc_m,
                v_acc_m=sample.v_acc_m,
                vel_n_ms=sample.vel_n_ms,
                vel_e_ms=sample.vel_e_ms,
                vel_d_ms=sample.vel_d_ms,
                ground_speed_ms=sample.ground_speed_ms,
                heading_deg=sample.heading_deg,
                pdop=sample.pdop,
                time_accuracy_ns=sample.time_accuracy_ns,
                utc_ns=sample.utc_ns,
                leap_seconds=self.leap_seconds,
            )
            self.csv.write(segment, row.as_row(), stamped.mono_ns)
            self.samples_recorded += 1
            self.last_fix = sample
            self._note(stamped.mono_ns)

    def stats(self, now_mono_ns: int) -> dict[str, Any]:
        """Status fragment, extended with fix quality."""
        base = super().stats(now_mono_ns)
        fix = self.last_fix
        base.update(
            {
                "fix_type": fix.fix_type if fix else None,
                "fix_name": fix.fix_name if fix else None,
                "fix_ok": fix.fix_ok if fix else None,
                "num_sv": fix.num_sv if fix else None,
                "pdop": fix.pdop if fix else None,
                "carrier_solution": fix.carrier_solution if fix else None,
                "leap_seconds": self.leap_seconds,
            }
        )
        return base
