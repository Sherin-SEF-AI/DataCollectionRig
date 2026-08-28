"""u-blox UBX protocol: ``NAV-PVT`` parsing and ``CFG-VALSET`` construction.

Pure. Nothing here performs I/O; the reader thread supplies frames and writes
whatever :func:`build_configuration` returns.

Why ``CFG-VALSET`` and not ``CFG-MSG``
--------------------------------------
The NEO-F9P is a generation-9 receiver and uses the *configuration interface*:
settings are key/value pairs addressed by a 32-bit key rather than the legacy
per-message ``CFG-MSG`` records. The legacy messages are still accepted by some
firmware but are deprecated and silently ignored on others, which would leave
the receiver emitting its power-on default (NMEA at 1 Hz) while the engine
logged an empty UBX stream and reported no error. Using the documented
interface makes a configuration failure visible as a missing ``ACK-ACK``.

Configuration is written to the **RAM layer only**. Two reasons: flash has a
finite write endurance and there is no reason to spend it every session, and a
receiver that reverts to defaults on power cycle forces the engine to configure
explicitly at every open, so a session can never inherit a configuration nobody
recorded.

Time without PPS
----------------
``NAV-PVT`` carries UTC and ``iTOW``, but the message describes the *navigation
solution*, not the instant it reached the host: it is computed, queued, and
delivered over USB with an unmodelled latency of tens of milliseconds. The
receiver's own accuracy estimate ``tAcc`` describes its solution, not that
transport delay, so it must not be reported as the accuracy of the host-side
timestamp. The engine records both the arrival stamp and the reported time and
models the relationship in :mod:`blucap.sensors.timebase`; this module only
reports what the receiver said.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Final

__all__ = [
    "GnssFix",
    "GpsTimeInfo",
    "UBX_NAV_PVT",
    "UBX_NAV_SAT",
    "UBX_NAV_TIMEGPS",
    "UBX_MON_VER",
    "UBX_ACK_ACK",
    "UBX_ACK_NAK",
    "FIX_TYPE_NAMES",
    "parse_nav_pvt",
    "parse_nav_timegps",
    "parse_ack",
    "parse_mon_ver",
    "build_configuration",
    "build_valset",
    "build_valget",
    "build_mon_ver",
    "CONFIG_KEY_NAMES",
]

#: ``(class << 8) | id`` identifiers, matching :attr:`framing.Frame.kind`.
UBX_NAV_PVT: Final[int] = 0x0107
UBX_NAV_SAT: Final[int] = 0x0135
UBX_NAV_TIMEGPS: Final[int] = 0x0120
UBX_RXM_RAWX: Final[int] = 0x0215
UBX_RXM_SFRBX: Final[int] = 0x0213
UBX_MON_VER: Final[int] = 0x0A04
UBX_ACK_ACK: Final[int] = 0x0501
UBX_ACK_NAK: Final[int] = 0x0500

#: ``NAV-PVT`` is a fixed 92-byte message on all generation-9 firmware.
#:
#: The field order below is written out rather than left as an opaque format
#: string because a single wrong character here is undetectable by inspection
#: and shifts every subsequent field silently::
#:
#:      0 U4 iTOW      20 U1 fixType   40 U4 hAcc      68 U4 sAcc
#:      4 U2 year      21 X1 flags     44 U4 vAcc      72 U4 headAcc
#:      6 U1 month     22 X1 flags2    48 I4 velN      76 U2 pDOP
#:      7 U1 day       23 U1 numSV     52 I4 velE      78 X2 flags3
#:      8 U1 hour      24 I4 lon       56 I4 velD      80 U1[4] reserved
#:      9 U1 min       28 I4 lat       60 I4 gSpeed    84 I4 headVeh
#:     10 U1 sec       32 I4 height    64 I4 headMot   88 I2 magDec
#:     11 X1 valid     36 I4 hMSL                      90 U2 magAcc
#:     12 U4 tAcc
#:     16 I4 nano
#:
#: :data:`_NAV_PVT_LEN` is asserted against ``struct.calcsize`` at import so a
#: future edit to the format cannot disagree with the documented length.
_NAV_PVT_LEN: Final[int] = 92
_NAV_PVT: Final[struct.Struct] = struct.Struct("<IHBBBBBBIiBBBBiiiiIIiiiiiIIHH4xihH")
assert _NAV_PVT.size == _NAV_PVT_LEN, f"NAV-PVT format is {_NAV_PVT.size} B, expected {_NAV_PVT_LEN}"

#: ``fixType`` (byte 20) decoded for humans. Recorded as the integer; this map
#: exists for the CLI and the health record only.
FIX_TYPE_NAMES: Final[dict[int, str]] = {
    0: "none",
    1: "dead-reckoning",
    2: "2d",
    3: "3d",
    4: "gnss+dr",
    5: "time-only",
}

# ---------------------------------------------------------------------------
# Configuration keys (u-blox generation 9 configuration interface)
# ---------------------------------------------------------------------------
# The two bits at 28..30 of a key encode its value width, so the encoder can
# size a value from its key alone rather than carrying a parallel table that
# could drift out of step.
_CFG_USBOUTPROT_UBX: Final[int] = 0x10780001
_CFG_USBOUTPROT_NMEA: Final[int] = 0x10780002
_CFG_MSGOUT_NAV_PVT_USB: Final[int] = 0x20910009
_CFG_MSGOUT_NAV_SAT_USB: Final[int] = 0x20910018
_CFG_MSGOUT_NAV_TIMEGPS_USB: Final[int] = 0x2091004B
_CFG_MSGOUT_RXM_RAWX_USB: Final[int] = 0x209102A7
_CFG_MSGOUT_RXM_SFRBX_USB: Final[int] = 0x20910234
_CFG_RATE_MEAS: Final[int] = 0x30210001
_CFG_RATE_NAV: Final[int] = 0x30210002
_CFG_NAVSPG_DYNMODEL: Final[int] = 0x20110021

#: ``CFG-NAVSPG-DYNMODEL`` enumeration.
_DYNMODEL: Final[dict[str, int]] = {
    "portable": 0,
    "stationary": 2,
    "pedestrian": 3,
    "automotive": 4,
    "sea": 5,
    "airborne1g": 6,
}

#: Write to RAM only. See the module docstring.
_LAYER_RAM: Final[int] = 0x01

#: Value width in bytes, indexed by the storage-size nibble of a config key.
_KEY_WIDTH: Final[dict[int, int]] = {0x1: 1, 0x2: 1, 0x3: 2, 0x4: 4, 0x5: 8}


@dataclass(frozen=True, slots=True)
class GnssFix:
    """One decoded ``NAV-PVT`` navigation solution.

    Every field is exactly what the receiver reported, converted to SI but
    otherwise unmassaged. Fields the receiver marks invalid are ``None`` rather
    than a plausible-looking wrong number -- an unresolved UTC time that
    silently reads as the year 2000 is far more dangerous downstream than an
    explicit absence.

    Attributes:
        itow_ms: GPS time of week in milliseconds. The receiver's own clock;
            monotonic within a week and the counter used for the clock fit.
        utc_ns: UTC as nanoseconds since the Unix epoch, or ``None`` when the
            receiver has not fully resolved date and time.
        time_accuracy_ns: The receiver's estimate of its *solution* time
            accuracy. Not the accuracy of the host timestamp -- see the module
            docstring.
        fix_type: Raw ``fixType``. See :data:`FIX_TYPE_NAMES`.
        fix_ok: Receiver's own validity gate (``flags`` bit 0). A 3D fix with
            ``fix_ok`` false must not be treated as a position.
        num_sv: Satellites used in the solution.
        lat_deg / lon_deg: Degrees, or ``None`` when ``fix_ok`` is false.
        height_m: Height above the WGS84 ellipsoid.
        hmsl_m: Height above mean sea level.
        h_acc_m / v_acc_m: Horizontal and vertical accuracy estimates.
        vel_n_ms / vel_e_ms / vel_d_ms: NED velocity.
        ground_speed_ms: 2D ground speed.
        heading_deg: Heading of motion, or ``None`` when not valid.
        pdop: Position dilution of precision.
        carrier_solution: 0 none, 1 float RTK, 2 fixed RTK. Always 0 without a
            correction source; recorded so a later RTK deployment is visible.
    """

    itow_ms: int
    utc_ns: int | None
    time_accuracy_ns: int
    fix_type: int
    fix_ok: bool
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
    carrier_solution: int

    @property
    def fix_name(self) -> str:
        """Human label for :attr:`fix_type`."""
        return FIX_TYPE_NAMES.get(self.fix_type, f"unknown({self.fix_type})")


def _utc_ns(year: int, month: int, day: int, hour: int, minute: int, sec: int, nano: int) -> int:
    """Convert the receiver's broken-down UTC to Unix nanoseconds.

    Uses a pure civil-date algorithm rather than :mod:`datetime` so the
    conversion cannot be perturbed by the host's timezone database, and so it
    stays valid for the leap-second-free UTC the receiver reports.
    """
    y = year - (1 if month <= 2 else 0)
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    return ((days * 86400 + hour * 3600 + minute * 60 + sec) * 1_000_000_000) + nano


def parse_nav_pvt(payload: bytes) -> GnssFix | None:
    """Decode a ``UBX-NAV-PVT`` payload.

    Args:
        payload: Frame payload with framing and checksum already stripped.

    Returns:
        The decoded fix, or ``None`` if the payload is not a well-formed
        ``NAV-PVT``. Never raises: a malformed message must be counted and
        skipped, not kill the reader thread.
    """
    if len(payload) < _NAV_PVT_LEN:
        return None
    try:
        (
            itow, year, month, day, hour, minute, sec, valid, t_acc, nano,
            fix_type, flags, _flags2, num_sv, lon, lat, height, hmsl,
            h_acc, v_acc, vel_n, vel_e, vel_d, gspeed, head_mot,
            _s_acc, head_acc, pdop, _flags3, _head_veh, _mag_dec, _mag_acc,
        ) = _NAV_PVT.unpack(payload[:_NAV_PVT_LEN])
    except struct.error:
        return None

    # bit0 validDate, bit1 validTime, bit2 fullyResolved. All three are needed
    # before the timestamp is worth anything: the receiver publishes a running
    # clock from the moment it powers on, long before it has decoded enough
    # navigation data to know what time it actually is.
    resolved = (valid & 0x07) == 0x07
    fix_ok = bool(flags & 0x01)
    positioned = fix_ok and fix_type in (2, 3, 4)

    return GnssFix(
        itow_ms=itow,
        utc_ns=_utc_ns(year, month, day, hour, minute, sec, nano) if resolved else None,
        time_accuracy_ns=t_acc,
        fix_type=fix_type,
        fix_ok=fix_ok,
        num_sv=num_sv,
        lat_deg=lat * 1e-7 if positioned else None,
        lon_deg=lon * 1e-7 if positioned else None,
        height_m=height / 1000.0 if positioned else None,
        hmsl_m=hmsl / 1000.0 if positioned else None,
        h_acc_m=h_acc / 1000.0,
        v_acc_m=v_acc / 1000.0,
        vel_n_ms=vel_n / 1000.0,
        vel_e_ms=vel_e / 1000.0,
        vel_d_ms=vel_d / 1000.0,
        ground_speed_ms=gspeed / 1000.0,
        heading_deg=head_mot * 1e-5 if head_acc else None,
        pdop=pdop * 0.01,
        carrier_solution=(flags >> 6) & 0x03,
    )


#: Human names for the keys this module writes, so an ``ACK-NAK`` or a
#: ``VALGET`` readback mismatch can be reported by name instead of as a bare
#: hex constant nobody can look up under time pressure.
CONFIG_KEY_NAMES: Final[dict[int, str]] = {
    _CFG_USBOUTPROT_UBX: "CFG-USBOUTPROT-UBX",
    _CFG_USBOUTPROT_NMEA: "CFG-USBOUTPROT-NMEA",
    _CFG_MSGOUT_NAV_PVT_USB: "CFG-MSGOUT-UBX_NAV_PVT_USB",
    _CFG_MSGOUT_NAV_SAT_USB: "CFG-MSGOUT-UBX_NAV_SAT_USB",
    _CFG_MSGOUT_NAV_TIMEGPS_USB: "CFG-MSGOUT-UBX_NAV_TIMEGPS_USB",
    _CFG_MSGOUT_RXM_RAWX_USB: "CFG-MSGOUT-UBX_RXM_RAWX_USB",
    _CFG_MSGOUT_RXM_SFRBX_USB: "CFG-MSGOUT-UBX_RXM_SFRBX_USB",
    _CFG_RATE_MEAS: "CFG-RATE-MEAS",
    _CFG_RATE_NAV: "CFG-RATE-NAV",
    _CFG_NAVSPG_DYNMODEL: "CFG-NAVSPG-DYNMODEL",
}


@dataclass(frozen=True, slots=True)
class GpsTimeInfo:
    """Decoded ``UBX-NAV-TIMEGPS``.

    Exists for one field: ``leap_seconds``. The GPS-to-UTC offset changes by
    international agreement and hard-coding today's value into a recording
    engine guarantees it is wrong at some future date, silently, in a way that
    shifts every absolute timestamp by a whole second. The receiver knows the
    current value; this asks it.

    Attributes:
        itow_ms: GPS time of week, milliseconds.
        week: GPS week number, or ``None`` if the receiver says it is invalid.
        leap_seconds: Current GPS-UTC offset, or ``None`` if invalid. Never
            defaulted.
        time_accuracy_ns: Receiver's estimate for its own solution.
    """

    itow_ms: int
    week: int | None
    leap_seconds: int | None
    time_accuracy_ns: int


def parse_nav_timegps(payload: bytes) -> GpsTimeInfo | None:
    """Decode ``UBX-NAV-TIMEGPS`` (16 bytes).

    Args:
        payload: Frame payload, framing already stripped.

    Returns:
        The decoded record, or ``None`` if malformed. Never raises.
    """
    if len(payload) < 16:
        return None
    try:
        itow, _ftow, week, leap_s, valid, t_acc = struct.unpack("<IihbBI", payload[:16])
    except struct.error:
        return None
    # bit0 towValid, bit1 weekValid, bit2 leapSValid.
    return GpsTimeInfo(
        itow_ms=itow,
        week=week if valid & 0x02 else None,
        leap_seconds=leap_s if valid & 0x04 else None,
        time_accuracy_ns=t_acc,
    )


def parse_ack(kind: int, payload: bytes) -> tuple[bool, int] | None:
    """Decode ``UBX-ACK-ACK`` / ``UBX-ACK-NAK``.

    Args:
        kind: The frame's ``(class << 8) | id``.
        payload: Two bytes naming the acknowledged message.

    Returns:
        ``(accepted, acked_kind)``, or ``None`` if this is not an ack frame.
    """
    if kind not in (UBX_ACK_ACK, UBX_ACK_NAK) or len(payload) < 2:
        return None
    return kind == UBX_ACK_ACK, (payload[0] << 8) | payload[1]


def parse_mon_ver(payload: bytes) -> dict[str, object] | None:
    """Decode ``UBX-MON-VER`` into software/hardware/extension strings.

    Recorded verbatim in the manifest. It is what lets a later reader work out
    which interface description the configuration keys in this module must be
    checked against, which matters because those keys are firmware-generation
    specific.

    Args:
        payload: Frame payload.

    Returns:
        ``{"software": str, "hardware": str, "extensions": [str, ...]}`` or
        ``None`` if too short.
    """
    if len(payload) < 40:
        return None

    def _text(chunk: bytes) -> str:
        return chunk.split(b"\x00", 1)[0].decode("ascii", errors="replace")

    extensions = [
        _text(payload[40 + i : 70 + i]) for i in range(0, max(0, len(payload) - 40), 30)
    ]
    return {
        "software": _text(payload[0:30]),
        "hardware": _text(payload[30:40]),
        "extensions": [e for e in extensions if e],
    }


def build_mon_ver() -> bytes:
    """Build a ``UBX-MON-VER`` poll request (empty payload)."""
    return _frame(0x0A, 0x04, b"")


def build_valget(keys: list[int]) -> bytes:
    """Build a ``UBX-CFG-VALGET`` poll for a batch of keys.

    Used to read back what the receiver actually stored after a
    :func:`build_valset`. The configuration keys in this module are
    firmware-generation specific; reading them back turns a wrong constant into
    a diagnosable mismatch instead of a receiver that quietly emits nothing.

    Args:
        keys: Configuration keys to read from the RAM layer.

    Returns:
        A complete UBX frame.
    """
    body = bytearray([0x00, 0x00, 0x00, 0x00])  # version 0, layer RAM, reserved
    for key in keys:
        body += struct.pack("<I", key)
    return _frame(0x06, 0x8B, bytes(body))


def build_valset(pairs: list[tuple[int, int]]) -> bytes:
    """Build one ``UBX-CFG-VALSET`` frame body for a batch of key/value pairs.

    Args:
        pairs: ``(key, value)`` tuples. Each value is encoded at the width the
            key itself declares in bits 28..30.

    Returns:
        The frame body ``CLASS ID LEN_LO LEN_HI PAYLOAD``, ready for the
        checksum and sync bytes added by :func:`_frame`.

    Raises:
        ValueError: If a key declares a storage width this encoder does not
            know, which would otherwise produce a silently malformed message.
    """
    body = bytearray([0x00, _LAYER_RAM, 0x00, 0x00])
    for key, value in pairs:
        width = _KEY_WIDTH.get((key >> 28) & 0x07)
        if width is None:
            raise ValueError(f"config key 0x{key:08x} declares an unsupported storage width")
        body += struct.pack("<I", key)
        body += value.to_bytes(width, "little", signed=False)
    return _frame(0x06, 0x8A, bytes(body))


def _frame(cls: int, msg_id: int, payload: bytes) -> bytes:
    """Wrap a payload in UBX sync bytes, length and checksum."""
    body = bytes([cls, msg_id]) + struct.pack("<H", len(payload)) + payload
    ck_a = 0
    ck_b = 0
    for byte in body:
        ck_a = (ck_a + byte) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    return b"\xb5\x62" + body + bytes([ck_a, ck_b])


def build_configuration(
    *,
    nav_rate_hz: int,
    dynamic_model: str,
    include_nav_sat: bool,
    include_raw_observables: bool,
) -> list[bytes]:
    """Build the ordered configuration frames to send at port open.

    Every session configures the receiver from scratch rather than assuming a
    previous state, because settings live in RAM (see the module docstring) and
    because a receiver shared with other software may have been left in any
    mode at all.

    Args:
        nav_rate_hz: Navigation solution rate.
        dynamic_model: One of :data:`_DYNMODEL`.
        include_nav_sat: Enable per-satellite ``NAV-SAT`` reporting.
        include_raw_observables: Enable ``RXM-RAWX`` and ``RXM-SFRBX`` for
            post-processed centimetre positioning.

    Returns:
        Complete UBX frames to write in order. Each expects an ``ACK-ACK``.

    Raises:
        ValueError: If ``dynamic_model`` is unknown or ``nav_rate_hz`` is not a
            rate the receiver can express as an integer millisecond period.
    """
    if dynamic_model not in _DYNMODEL:
        raise ValueError(f"unknown dynamic model {dynamic_model!r}; known: {sorted(_DYNMODEL)}")
    if not 1 <= nav_rate_hz <= 25:
        raise ValueError(f"nav_rate_hz must be 1..25, got {nav_rate_hz}")

    period_ms = round(1000 / nav_rate_hz)

    return [
        # NMEA off, UBX on. A default receiver emits both; leaving NMEA enabled
        # would double the bytes on the wire and force the framer to discard
        # every sentence.
        build_valset(
            [
                (_CFG_USBOUTPROT_NMEA, 0),
                (_CFG_USBOUTPROT_UBX, 1),
            ]
        ),
        build_valset(
            [
                (_CFG_RATE_MEAS, period_ms),
                (_CFG_RATE_NAV, 1),
                (_CFG_NAVSPG_DYNMODEL, _DYNMODEL[dynamic_model]),
            ]
        ),
        build_valset(
            [
                # Rate is "every Nth navigation solution"; 1 means every one.
                (_CFG_MSGOUT_NAV_PVT_USB, 1),
                # Always on, and cheap at one message per solution: it is the
                # only source of the current GPS-UTC leap-second offset, which
                # must never be hard-coded.
                (_CFG_MSGOUT_NAV_TIMEGPS_USB, 1),
                (_CFG_MSGOUT_NAV_SAT_USB, 1 if include_nav_sat else 0),
                (_CFG_MSGOUT_RXM_RAWX_USB, 1 if include_raw_observables else 0),
                (_CFG_MSGOUT_RXM_SFRBX_USB, 1 if include_raw_observables else 0),
            ]
        ),
    ]


def configuration_keys(
    *, include_nav_sat: bool, include_raw_observables: bool
) -> list[int]:
    """Keys that :func:`build_configuration` writes, for a ``VALGET`` readback.

    Args:
        include_nav_sat: Must match the value passed to
            :func:`build_configuration`.
        include_raw_observables: Likewise.

    Returns:
        Every key written, in the same order, so the readback can be compared
        item for item.
    """
    keys = [
        _CFG_USBOUTPROT_NMEA,
        _CFG_USBOUTPROT_UBX,
        _CFG_RATE_MEAS,
        _CFG_RATE_NAV,
        _CFG_NAVSPG_DYNMODEL,
        _CFG_MSGOUT_NAV_PVT_USB,
        _CFG_MSGOUT_NAV_TIMEGPS_USB,
    ]
    if include_nav_sat:
        keys.append(_CFG_MSGOUT_NAV_SAT_USB)
    if include_raw_observables:
        keys += [_CFG_MSGOUT_RXM_RAWX_USB, _CFG_MSGOUT_RXM_SFRBX_USB]
    return keys
