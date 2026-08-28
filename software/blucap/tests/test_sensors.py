"""Tests for the serial sensor stack.

Everything here runs with no hardware and no third-party imports, because
:mod:`blucap.sensors` deliberately depends on nothing outside the standard
library. The framing, protocol and timing modules are pure -- they read no
clock and open no files -- so these assertions are exact rather than
timing-dependent, the same property that makes ``test_sync_monitor.py``
deterministic.
"""

from __future__ import annotations

import random
import struct
from datetime import UTC, datetime

import pytest

from blucap.sensors import ublox, xsens
from blucap.sensors.framing import (
    UBloxFramer,
    XBusFramer,
    ubx_checksum,
    xbus_checksum,
)
from blucap.sensors.records import GNSS_COLUMNS, IMU_COLUMNS, ImuRow
from blucap.sensors.timefit import CounterFit

# ---------------------------------------------------------------- helpers


def xbus_frame(mid: int, payload: bytes) -> bytes:
    """Build a valid XBus frame."""
    body = bytes([0xFF, mid, len(payload)]) + payload
    return b"\xfa" + body + bytes([xbus_checksum(body)])


def ubx_frame(cls: int, msg_id: int, payload: bytes) -> bytes:
    """Build a valid UBX frame."""
    body = bytes([cls, msg_id]) + struct.pack("<H", len(payload)) + payload
    a, b = ubx_checksum(body)
    return b"\xb5\x62" + body + bytes([a, b])


def mtdata2(stf: int = 123456, counter: int = 1000) -> bytes:
    """Build an MTData2 frame carrying counter, time, accel and gyro."""

    def pkt(xdi: int, raw: bytes) -> bytes:
        return struct.pack(">HB", xdi, len(raw)) + raw

    payload = (
        pkt(xsens.XDI_PACKET_COUNTER, struct.pack(">H", counter))
        + pkt(xsens.XDI_SAMPLE_TIME_FINE, struct.pack(">I", stf))
        + pkt(xsens.XDI_ACCELERATION, struct.pack(">3f", 0.1, -0.2, 9.81))
        + pkt(xsens.XDI_RATE_OF_TURN, struct.pack(">3f", 0.01, 0.02, -0.03))
    )
    return xbus_frame(xsens.MID_MTDATA2, payload)


def nav_pvt(**over: int) -> bytes:
    """Build a NAV-PVT payload with sensible defaults."""
    f = dict(
        itow=123456789, year=2026, month=8, day=16, hour=11, minute=30, sec=45,
        valid=0x07, tacc=30000, nano=250000, fix=3, flags=0x01, flags2=0, nsv=14,
        lon=774600000, lat=128000000, height=920000, hmsl=900000, hacc=1200,
        vacc=1800, vn=100, ve=-200, vd=50, gs=1500, hm=4500000, sacc=300,
        hacc2=200000, pdop=180, flags3=0, hveh=0, mdec=0, macc=0,
    )
    f.update(over)
    return struct.pack(
        "<IHBBBBBBIiBBBBiiiiIIiiiiiIIHH4xihH",
        f["itow"], f["year"], f["month"], f["day"], f["hour"], f["minute"],
        f["sec"], f["valid"], f["tacc"], f["nano"], f["fix"], f["flags"],
        f["flags2"], f["nsv"], f["lon"], f["lat"], f["height"], f["hmsl"],
        f["hacc"], f["vacc"], f["vn"], f["ve"], f["vd"], f["gs"], f["hm"],
        f["sacc"], f["hacc2"], f["pdop"], f["flags3"], f["hveh"], f["mdec"], f["macc"],
    )


# ---------------------------------------------------------------- framing


def test_xbus_framer_decodes_two_frames_in_one_chunk() -> None:
    a, b = mtdata2(stf=1), mtdata2(stf=2)
    frames = XBusFramer().feed(a + b)
    assert [f.kind for f in frames] == [xsens.MID_MTDATA2] * 2
    assert frames[0].raw == a


@pytest.mark.parametrize("split", range(1, 40))
def test_xbus_framer_survives_a_split_at_every_offset(split: int) -> None:
    """A USB read never returns whole frames by arrangement."""
    blob = mtdata2(stf=7)
    framer = XBusFramer()
    out = framer.feed(blob[:split]) + framer.feed(blob[split:])
    assert len(out) == 1
    assert xsens.parse_mtdata2(out[0].payload).sample_time_fine == 7


def test_xbus_framer_recovers_from_a_corrupt_frame() -> None:
    good = mtdata2(stf=99)
    bad = bytearray(mtdata2(stf=1))
    bad[6] ^= 0xFF
    framer = XBusFramer()
    out = framer.feed(bytes(bad) + good)
    assert len(out) == 1
    assert xsens.parse_mtdata2(out[0].payload).sample_time_fine == 99
    assert framer.stats.checksum_errors == 1


def test_xbus_corruption_sweep_always_terminates_and_recovers() -> None:
    """Flip a bit at every byte position; the framer must never wedge.

    A dropped or altered byte shifts every subsequent length field, so a framer
    that trusts the next length after a failure consumes good data until it
    happens to realign. Recovery must be bounded.
    """
    base = b"".join(mtdata2(stf=i, counter=i) for i in range(6))
    for position in range(len(base)):
        for mask in (0x01, 0x80, 0xFF):
            corrupted = bytearray(base)
            corrupted[position] ^= mask
            framer = XBusFramer()
            frames = framer.feed(bytes(corrupted))
            # Two of six survive in the worst measured case: corrupting a
            # *length* byte makes the framer skip over the frames the bad
            # length claimed to cover, so the loss exceeds the damaged frame.
            # That is inherent to a length-prefixed protocol -- what matters is
            # that it always terminates, always recovers, and never grows.
            assert len(frames) >= 2, (position, mask, len(frames))
            assert framer.buffered <= len(base)


def test_ublox_framer_skips_nmea_and_counts_it() -> None:
    """A default-configured receiver emits NMEA on the same wire."""
    good = ubx_frame(0x01, 0x07, nav_pvt())
    framer = UBloxFramer()
    out = framer.feed(b"$GNGGA,123519,4807.038,N*47\r\n" + good)
    assert len(out) == 1
    assert framer.stats.bytes_discarded == 29


def test_ublox_framer_rejects_an_implausible_length() -> None:
    """A corrupt length must not make the framer withhold good data."""
    good = ubx_frame(0x01, 0x35, bytes(64))
    framer = UBloxFramer()
    out = framer.feed(b"\xb5\x62\x01\x07\xff\xff" + bytes(8) + good)
    assert [f.kind for f in out] == [0x0135]
    assert framer.stats.resyncs >= 1


def test_framers_bound_memory_on_pure_garbage() -> None:
    """A wrong baud rate looks exactly like this."""
    framer = UBloxFramer()
    for _ in range(40):
        framer.feed(bytes(range(256)) * 40)
    assert framer.buffered < 4096


# ---------------------------------------------------------------- xsens


def test_mtdata2_decodes_and_absent_fields_are_none() -> None:
    sample = xsens.parse_mtdata2(XBusFramer().feed(mtdata2())[0].payload)
    assert sample.sample_time_fine == 123456
    assert sample.packet_counter == 1000
    assert sample.accel_ms2 == pytest.approx((0.1, -0.2, 9.81), abs=1e-6)
    # Not requested, therefore absent -- and absent must never read as zero.
    assert sample.mag_au is None
    assert sample.quaternion is None
    assert sample.temperature_c is None


def test_mtdata2_skips_unknown_identifiers_without_failing() -> None:
    """A firmware update that adds an output must not stop the rig."""
    extra = struct.pack(">HB", 0x7788, 4) + b"\xde\xad\xbe\xef"
    payload = XBusFramer().feed(mtdata2())[0].payload + extra
    sample = xsens.parse_mtdata2(payload)
    assert sample.unknown_packets == 1
    assert sample.accel_ms2 is not None


def test_output_configuration_always_requests_sample_time_fine() -> None:
    """The timing model cannot work without it, whatever else is disabled."""
    frame = xsens.build_output_configuration(rate_hz=100)
    items = xsens.parse_output_configuration(frame[4:-1])
    assert any(i.data_identifier == xsens.XDI_SAMPLE_TIME_FINE for i in items)


def test_goto_config_matches_the_documented_constant() -> None:
    """``FA FF 30 00 D1`` is published by Xsens; it validates the checksum."""
    assert xsens.build_goto_config().hex() == "faff3000d1"


def test_output_configuration_echo_reveals_a_rounded_rate() -> None:
    """The device silently rounds; recording the request would be a lie."""
    requested = xsens.parse_output_configuration(
        xsens.build_output_configuration(rate_hz=100)[4:-1]
    )
    echo = b"".join(
        struct.pack(">HH", i.data_identifier, 50 if i.rate_hz == 100 else i.rate_hz)
        for i in requested
    )
    accepted = xsens.parse_output_configuration(echo)
    mismatched = [
        (r.data_identifier, r.rate_hz, a.rate_hz)
        for r, a in zip(requested, accepted)
        if r.rate_hz != a.rate_hz
    ]
    assert mismatched


# ---------------------------------------------------------------- ublox


def test_nav_pvt_is_exactly_92_bytes() -> None:
    assert len(nav_pvt()) == 92


def test_nav_pvt_decodes_position_and_utc() -> None:
    fix = ublox.parse_nav_pvt(nav_pvt())
    assert fix is not None
    assert fix.fix_name == "3d"
    assert fix.lat_deg == pytest.approx(12.8)
    assert fix.lon_deg == pytest.approx(77.46)
    assert fix.num_sv == 14
    # Derived rather than hard-coded, so the assertion states the intent
    # (2026-08-16T11:30:45.000250Z) instead of a magic integer.
    expected = datetime(2026, 8, 16, 11, 30, 45, tzinfo=UTC)
    assert fix.utc_ns == int(expected.timestamp()) * 10**9 + 250_000


def test_nav_pvt_unresolved_time_is_none_not_a_plausible_date() -> None:
    """A receiver publishes a running clock long before it knows the time."""
    assert ublox.parse_nav_pvt(nav_pvt(valid=0x03)).utc_ns is None


def test_nav_pvt_without_fix_has_no_position() -> None:
    fix = ublox.parse_nav_pvt(nav_pvt(flags=0x00))
    assert fix.lat_deg is None and fix.lon_deg is None


def test_nav_pvt_rejects_a_short_payload() -> None:
    assert ublox.parse_nav_pvt(b"\x00" * 50) is None


def test_leap_seconds_are_never_defaulted() -> None:
    """Hard-coding today's offset guarantees it is wrong at some future date."""
    valid = ublox.parse_nav_timegps(struct.pack("<IihbBI", 1, 0, 2380, 18, 0x07, 25))
    assert valid.leap_seconds == 18
    invalid = ublox.parse_nav_timegps(struct.pack("<IihbBI", 1, 0, 2380, 18, 0x03, 25))
    assert invalid.leap_seconds is None


def test_configuration_frames_are_well_formed_ubx() -> None:
    framer = UBloxFramer()
    frames = ublox.build_configuration(
        nav_rate_hz=5, dynamic_model="automotive",
        include_nav_sat=False, include_raw_observables=False,
    )
    decoded = []
    for frame in frames:
        decoded += framer.feed(frame)
    assert len(decoded) == len(frames)
    assert framer.stats.checksum_errors == 0


def test_configuration_rejects_an_unknown_dynamic_model() -> None:
    with pytest.raises(ValueError, match="unknown dynamic model"):
        ublox.build_configuration(
            nav_rate_hz=5, dynamic_model="rocket",
            include_nav_sat=False, include_raw_observables=False,
        )


# ---------------------------------------------------------------- timefit

TICKS = 10_000
RATE = 100


def _feed(fit: CounterFit, drift_ppm: float, latency, seconds: int = 90, seed: int = 1) -> list:
    rng = random.Random(seed)
    beta = 1.0 + drift_ppm / 1e6
    pairs = []
    for k in range(seconds * RATE):
        dev = int(k * TICKS / RATE)
        arrival = int(1_000_000_000 + beta * (dev * 1e9 / TICKS) + latency(rng, k))
        fit.add(dev, arrival)
        pairs.append((dev * 1e9 / TICKS, arrival))
    return pairs


def _ols_ppm(pairs: list) -> float:
    n = len(pairs)
    mx = sum(a for a, _ in pairs) / n
    my = sum(b for _, b in pairs) / n
    num = sum((a - mx) * (b - my) for a, b in pairs)
    den = sum((a - mx) ** 2 for a, _ in pairs)
    return (num / den - 1.0) * 1e6


def test_exact_line_is_recovered_exactly() -> None:
    fit = CounterFit(ticks_per_second=TICKS)
    _feed(fit, 37.0, lambda r, k: 0.0)
    assert fit.evaluate().drift_ppm == pytest.approx(37.0, abs=1e-3)


def test_theil_sen_beats_least_squares_under_one_sided_latency() -> None:
    """The executable justification for choosing a robust estimator.

    Transport latency is strictly one-sided, so squared error fits its moving
    mean. This is the measurement that decided the design.
    """

    def stalls(rng: random.Random, _k: int) -> float:
        return rng.expovariate(1 / 1_000_000.0) + (50e6 if rng.random() < 0.10 else 0.0)

    fit = CounterFit(ticks_per_second=TICKS)
    pairs = _feed(fit, 37.0, stalls)
    robust = fit.evaluate().drift_ppm
    assert abs(robust - 37.0) < abs(_ols_ppm(pairs) - 37.0)
    assert abs(robust - 37.0) < 1.0


def test_nothing_is_reported_before_convergence() -> None:
    """``None`` never means zero."""
    fit = CounterFit(ticks_per_second=TICKS)
    _feed(fit, 37.0, lambda r, k: 0.0, seconds=5)
    result = fit.evaluate()
    assert result.converged is False
    assert result.unmeasurable_reason
    for field in (
        "offset_ns", "drift_ppm", "drift_ppm_ci68_low", "drift_ppm_ci68_high",
        "residual_p50_ns", "residual_p95_ns", "residual_max_ns",
    ):
        assert getattr(result, field) is None, field


def test_reset_starts_a_new_epoch_uncontaminated_by_the_old() -> None:
    """A fit spanning a device reset is nonsense that looks precise."""
    fit = CounterFit(ticks_per_second=TICKS)
    _feed(fit, 37.0, lambda r, k: 0.0)
    assert fit.fit_epoch == 0
    fit.reset()
    assert fit.fit_epoch == 1
    _feed(fit, 120.0, lambda r, k: 0.0)
    assert fit.evaluate().drift_ppm == pytest.approx(120.0, abs=1e-2)


def test_offset_is_flagged_as_an_upper_bound_without_pps() -> None:
    fit = CounterFit(ticks_per_second=TICKS)
    _feed(fit, 10.0, lambda r, k: 0.0)
    assert fit.evaluate().offset_is_upper_bound is True


def test_confidence_interval_actually_covers() -> None:
    """An interval that does not cover is a fabricated uncertainty."""
    hits = 0
    trials = 40
    for seed in range(trials):
        truth = random.Random(seed).uniform(-150, 150)
        fit = CounterFit(ticks_per_second=TICKS)
        _feed(fit, truth, lambda r, k: r.expovariate(1 / 500_000.0), seconds=70, seed=seed + 9)
        result = fit.evaluate()
        if result.drift_ppm_ci68_low <= truth <= result.drift_ppm_ci68_high:
            hits += 1
    # A 68 % interval over 40 trials; the band is wide enough to be stable but
    # tight enough to catch an interval that is meaningless in either direction.
    assert 0.45 <= hits / trials <= 0.95, hits


def test_gnss_itow_at_one_khz_fits_too() -> None:
    fit = CounterFit(ticks_per_second=1000)
    for k in range(90 * 5):
        itow = k * 200
        fit.add(itow, int(5_000_000_000 + (1 + 15 / 1e6) * itow * 1e6))
    assert fit.evaluate().drift_ppm == pytest.approx(15.0, abs=0.5)


# ---------------------------------------------------------------- records


def test_disabled_columns_render_empty_never_zero() -> None:
    """A zero acceleration is a reading; an absent one is not."""
    row = ImuRow(
        seq=0, fit_epoch=0, dev_ticks=1, packet_counter=2, mono_ns=3, real_ns=4,
        accel_ms2=(0.0, 0.0, 0.0), gyro_rads=None, status_word=None,
        temperature_c=None, mag_au=None, quaternion=None,
    ).as_row()
    fields = dict(zip(IMU_COLUMNS, row))
    assert fields["ax_ms2"] == 0.0
    assert fields["gx_rads"] == ""
    assert fields["mx_au"] == ""
    assert fields["qw"] == ""


def test_column_sets_are_stable() -> None:
    """Downstream tooling pins these; append at the end only."""
    assert IMU_COLUMNS[:6] == (
        "seq", "fit_epoch", "dev_ticks", "packet_counter", "mono_ns", "real_ns",
    )
    assert GNSS_COLUMNS[:6] == (
        "seq", "fit_epoch", "itow_ms", "itow_unwrapped_ms", "mono_ns", "real_ns",
    )


def test_sensor_sidecars_are_not_named_like_camera_sidecars() -> None:
    """``verify.py`` globs ``frames_*`` and would recount a sensor as a camera."""
    from blucap.sensors.records import gnss_sidecar_filename, imu_sidecar_filename

    assert not imu_sidecar_filename("imu0", 3).startswith("frames_")
    assert not gnss_sidecar_filename("gnss0", 3).startswith("frames_")
    assert imu_sidecar_filename("imu0", 3) == "imu_imu0_00003.csv"


# ---------------------------------------------------------------- gui model


def _sensor_status(**over: object) -> dict:
    block = {
        "samples": 4499, "rate_hz": 100.02, "counter_gaps": 0,
        "last_sample_age_ms": 13.0,
        "time_fit": {"converged": True, "drift_ppm": -22.68, "residual_p95_ns": 1_240_000},
    }
    block.update(over)
    return {"sensors": {"imu0": block}}


def test_gui_omits_the_panel_entirely_on_a_camera_only_rig() -> None:
    from blucap.gui.model import sensor_tiles_from_status

    assert sensor_tiles_from_status({}) == []
    assert sensor_tiles_from_status({"cameras": {}}) == []


def test_gui_gnss_without_a_fix_is_not_green() -> None:
    """The failure this panel exists for.

    Every other panel is green while a receiver records no position at all, so
    an amber tile here is the only thing standing between the operator and a
    drive with no track.
    """
    from blucap.gui.model import PALETTE, sensor_tiles_from_status

    status = {"sensors": {"gnss0": {
        "samples": 224, "rate_hz": 5.02, "counter_gaps": 0, "last_sample_age_ms": 108.0,
        "fix_name": "none", "num_sv": 0,
        "time_fit": {"converged": True, "drift_ppm": 5.1, "residual_p95_ns": 5_260_000},
    }}}
    tile = sensor_tiles_from_status(status)[0]
    assert tile.kind == "gnss"
    assert tile.has_fix is False
    assert tile.colour == PALETTE["warn"]
    assert "fix none" in tile.headline()

    status["sensors"]["gnss0"].update({"fix_name": "3d", "num_sv": 14})
    assert sensor_tiles_from_status(status)[0].colour == PALETTE["ok"]


def test_gui_silent_sensor_reads_as_no_data() -> None:
    from blucap.gui.model import PALETTE, sensor_tiles_from_status

    tile = sensor_tiles_from_status(
        _sensor_status(samples=0, rate_hz=None, last_sample_age_ms=9400.0, time_fit=None)
    )[0]
    assert tile.stalled is True
    assert tile.colour == PALETTE["failed"]
    assert "NO DATA" in tile.headline()


def test_gui_renders_units_not_bare_numbers() -> None:
    """``fmt_optional`` takes a format spec; a str.format template is swallowed."""
    from blucap.gui.model import sensor_tiles_from_status

    tile = sensor_tiles_from_status(_sensor_status())[0]
    assert "100.0 Hz" in tile.headline()
    assert "ppm" in tile.detail() and "ms" in tile.detail()
    assert "-22.7 ppm" in tile.detail()


def test_gui_unmeasured_rate_is_a_dash_never_zero() -> None:
    from blucap.gui.model import DASH, sensor_tiles_from_status

    tile = sensor_tiles_from_status(_sensor_status(rate_hz=None, last_sample_age_ms=50.0))[0]
    assert DASH in tile.headline()
    assert "0.0 Hz" not in tile.headline()
