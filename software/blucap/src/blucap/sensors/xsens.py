"""Xsens XBus protocol: ``MTData2`` decoding and device configuration.

Pure. The reader thread supplies frames and writes whatever the builders here
return; nothing in this module performs I/O.

Why ``SampleTimeFine`` is always requested
------------------------------------------
The MTi-1 development board on this rig presents through an FTDI bridge whose
``latency_timer`` reads **16** ms, so bytes are held until the bridge's buffer
fills or that timer expires. At 100 Hz that is more than one sample period: the
host's arrival timestamp is quantised into bursts and cannot date a sample.

``SampleTimeFine`` is a 10 kHz counter generated inside the device at the
sampling instant, entirely free of USB effects. It is the only reliable source
of relative timing here, so it is requested unconditionally regardless of which
optional outputs are enabled -- :mod:`blucap.sensors.timefit` fits it against
``CLOCK_MONOTONIC`` and everything downstream depends on it existing.

Why the configuration acknowledgement is parsed rather than assumed
--------------------------------------------------------------------
``SetOutputConfiguration`` is answered by ``OutputConfiguration``, in which the
device **echoes the configuration it actually accepted** -- having silently
rounded every requested rate to a divisor of its internal base rate. Recording
the requested rate as though it were achieved would be exactly the kind of
fabricated number this codebase refuses. :func:`parse_output_configuration`
decodes the echo so the engine can record what was accepted and warn when it
differs from what was asked.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Final

__all__ = [
    "ImuSample",
    "OutputItem",
    "MID_MTDATA2",
    "MID_ERROR",
    "MID_WAKEUP",
    "XDI_SAMPLE_TIME_FINE",
    "parse_mtdata2",
    "parse_output_configuration",
    "parse_error",
    "build_output_configuration",
    "build_goto_config",
    "build_goto_measurement",
    "build_wakeup_ack",
    "build_req_product_code",
    "build_req_firmware",
    "build_req_device_id",
    "ERROR_CODES",
    "SAMPLE_TIME_FINE_HZ",
]

# --- Message identifiers ---------------------------------------------------
MID_REQ_DID: Final[int] = 0x00
MID_DEVICE_ID: Final[int] = 0x01
MID_GOTO_MEASUREMENT: Final[int] = 0x10
MID_GOTO_MEASUREMENT_ACK: Final[int] = 0x11
MID_REQ_FW_REV: Final[int] = 0x12
MID_FIRMWARE_REV: Final[int] = 0x13
MID_REQ_PRODUCT_CODE: Final[int] = 0x1C
MID_PRODUCT_CODE: Final[int] = 0x1D
MID_GOTO_CONFIG: Final[int] = 0x30
MID_GOTO_CONFIG_ACK: Final[int] = 0x31
MID_MTDATA2: Final[int] = 0x36
MID_WAKEUP: Final[int] = 0x3E
MID_WAKEUP_ACK: Final[int] = 0x3F
MID_ERROR: Final[int] = 0x42
MID_SET_OUTPUT_CONFIG: Final[int] = 0xC0
MID_OUTPUT_CONFIG: Final[int] = 0xC1

#: ``SampleTimeFine`` counts at 10 kHz on every MTi generation.
SAMPLE_TIME_FINE_HZ: Final[int] = 10_000

#: ``SampleTimeFine`` is a uint32, so it wraps every 2**32 / 10 kHz -- about
#: 4.97 days. The runtime unwraps it; the modulus lives here with the protocol.
SAMPLE_TIME_FINE_MODULUS: Final[int] = 1 << 32

#: ``PacketCounter`` is a uint16 and wraps every 65536 samples: 655 s at 100 Hz,
#: 164 s at 400 Hz. Short enough that a session will always see several wraps.
PACKET_COUNTER_MODULUS: Final[int] = 1 << 16

# --- Data identifiers ------------------------------------------------------
# An XDI packs [15:4] data type, [3:2] coordinate system (0 ENU, 1 NED, 2 NWU)
# and [1:0] precision (0 float32, 1 fp1220, 2 fp1632, 3 double). Every value
# below is the float32/ENU form, which is what the parser decodes.
XDI_TEMPERATURE: Final[int] = 0x0810
XDI_PACKET_COUNTER: Final[int] = 0x1020
XDI_SAMPLE_TIME_FINE: Final[int] = 0x1060
XDI_QUATERNION: Final[int] = 0x2010
XDI_ACCELERATION: Final[int] = 0x4020
XDI_RATE_OF_TURN: Final[int] = 0x8020
XDI_MAGNETIC_FIELD: Final[int] = 0xC020
XDI_STATUS_WORD: Final[int] = 0xE020

#: ``0xFFFF`` in a rate field means "with every sample" for outputs that have no
#: independent rate of their own.
RATE_WITH_EVERY_SAMPLE: Final[int] = 0xFFFF

#: ``Error`` (MID 0x42) payload byte. Recorded verbatim; the text is for the
#: operator, the code is what goes in the event.
ERROR_CODES: Final[dict[int, str]] = {
    0x03: "invalid period",
    0x04: "invalid message",
    0x1E: "timer overflow",
    0x20: "invalid baud rate",
    0x21: "invalid parameter",
    0x28: "device error",
}


@dataclass(frozen=True, slots=True)
class ImuSample:
    """One decoded ``MTData2`` message.

    Frozen because instances cross the reader-thread/asyncio boundary.

    Every optional field is ``None`` when the device did not send it, never a
    zero: a zero acceleration is a physically meaningful reading and must not
    be confused with an absent one.

    Attributes:
        sample_time_fine: Raw 10 kHz device counter, exactly as received and
            **not** unwrapped -- unwrapping is the runtime's job because it
            needs cross-sample state. ``None`` would mean the device is not
            emitting it, which the engine treats as a configuration failure.
        packet_counter: Raw uint16 sequence counter. Gaps in it are the
            device's own account of samples it never delivered, which is the
            IMU analogue of a v4l2 sequence gap.
        accel_ms2: Calibrated acceleration (x, y, z) in m/s^2.
        gyro_rads: Calibrated angular rate (x, y, z) in rad/s.
        mag_au: Magnetic field in arbitrary units, normalised to earth field.
        temperature_c: Die temperature in degrees Celsius.
        quaternion: On-board orientation estimate (w, x, y, z). A filtered
            product, not a measurement.
        status_word: Device status bitfield, recorded raw.
        unknown_packets: Data identifiers this parser skipped. Non-zero means
            the device is emitting something newer than this code understands,
            which is informative rather than fatal.
    """

    sample_time_fine: int | None
    packet_counter: int | None
    accel_ms2: tuple[float, float, float] | None
    gyro_rads: tuple[float, float, float] | None
    mag_au: tuple[float, float, float] | None
    temperature_c: float | None
    quaternion: tuple[float, float, float, float] | None
    status_word: int | None
    unknown_packets: int


@dataclass(frozen=True, slots=True)
class OutputItem:
    """One entry of an output configuration.

    Attributes:
        data_identifier: The XDI.
        rate_hz: Requested or accepted rate. :data:`RATE_WITH_EVERY_SAMPLE`
            means the output rides along with every sample.
    """

    data_identifier: int
    rate_hz: int


def _frame(mid: int, payload: bytes = b"") -> bytes:
    """Wrap a payload in XBus framing with its checksum."""
    if len(payload) < 0xFF:
        body = bytes([0xFF, mid, len(payload)]) + payload
    else:
        body = bytes([0xFF, mid, 0xFF]) + struct.pack(">H", len(payload)) + payload
    return b"\xfa" + body + bytes([(-sum(body)) & 0xFF])


def build_goto_config() -> bytes:
    """Build ``GoToConfig``. Answered by ``GoToConfigAck``."""
    return _frame(MID_GOTO_CONFIG)


def build_goto_measurement() -> bytes:
    """Build ``GoToMeasurement``. Streaming begins after its ack."""
    return _frame(MID_GOTO_MEASUREMENT)


def build_wakeup_ack() -> bytes:
    """Build ``WakeUpAck``.

    A freshly powered MTi emits ``WakeUp`` for about half a second and waits for
    this before entering config mode. Answering it makes the open deterministic
    instead of depending on that window having elapsed.
    """
    return _frame(MID_WAKEUP_ACK)


def build_req_device_id() -> bytes:
    """Build ``ReqDID``. Answered by ``DeviceID``."""
    return _frame(MID_REQ_DID)


def build_req_product_code() -> bytes:
    """Build ``ReqProductCode``. Answered by ``ProductCode``, an ASCII string."""
    return _frame(MID_REQ_PRODUCT_CODE)


def build_req_firmware() -> bytes:
    """Build ``ReqFWRev``. Answered by ``FirmwareRev``."""
    return _frame(MID_REQ_FW_REV)


def build_output_configuration(
    *, rate_hz: int, include_magnetometer: bool = False, include_quaternion: bool = False
) -> bytes:
    """Build ``SetOutputConfiguration``.

    ``SampleTimeFine`` and ``PacketCounter`` are always included: the first is
    the only usable time source on this transport (see the module docstring),
    and the second is the only way to detect samples the device dropped before
    they ever reached the host.

    Args:
        rate_hz: Requested output data rate.
        include_magnetometer: Add calibrated magnetic field.
        include_quaternion: Add the on-board orientation estimate.

    Returns:
        A complete XBus frame.

    Raises:
        ValueError: If ``rate_hz`` is outside what any MTi supports.
    """
    if not 1 <= rate_hz <= 2000:
        raise ValueError(f"rate_hz must be 1..2000, got {rate_hz}")

    items: list[OutputItem] = [
        # Timing first, so a truncated configuration still carries the clock.
        OutputItem(XDI_PACKET_COUNTER, RATE_WITH_EVERY_SAMPLE),
        OutputItem(XDI_SAMPLE_TIME_FINE, RATE_WITH_EVERY_SAMPLE),
        OutputItem(XDI_ACCELERATION, rate_hz),
        OutputItem(XDI_RATE_OF_TURN, rate_hz),
        OutputItem(XDI_STATUS_WORD, RATE_WITH_EVERY_SAMPLE),
        OutputItem(XDI_TEMPERATURE, 1),
    ]
    if include_magnetometer:
        items.append(OutputItem(XDI_MAGNETIC_FIELD, rate_hz))
    if include_quaternion:
        items.append(OutputItem(XDI_QUATERNION, rate_hz))

    payload = b"".join(struct.pack(">HH", i.data_identifier, i.rate_hz) for i in items)
    return _frame(MID_SET_OUTPUT_CONFIG, payload)


def parse_output_configuration(payload: bytes) -> list[OutputItem]:
    """Decode an ``OutputConfiguration`` echo.

    Args:
        payload: Frame payload -- repeated ``(uint16 XDI, uint16 rate)``.

    Returns:
        What the device says it accepted. Compare against the request: a
        difference means the device rounded a rate, and the achieved rate is
        this one.
    """
    items: list[OutputItem] = []
    for offset in range(0, len(payload) - 3, 4):
        xdi, rate = struct.unpack_from(">HH", payload, offset)
        items.append(OutputItem(xdi, rate))
    return items


def parse_error(payload: bytes) -> tuple[int, str]:
    """Decode an ``Error`` message.

    Args:
        payload: One byte of error code.

    Returns:
        ``(code, description)``. An unrecognised code still returns its number
        rather than being swallowed.
    """
    if not payload:
        return (-1, "empty error payload")
    code = payload[0]
    return code, ERROR_CODES.get(code, f"unknown error code 0x{code:02x}")


def parse_mtdata2(payload: bytes) -> ImuSample:
    """Decode an ``MTData2`` payload.

    The payload is a concatenation of ``(uint16 XDI, uint8 length, value)``
    packets. An unrecognised identifier is skipped by its declared length and
    counted, never treated as fatal: a firmware update that adds an output must
    not stop the rig recording.

    Args:
        payload: Frame payload with framing and checksum stripped.

    Returns:
        The decoded sample. Never raises; a truncated packet ends the scan and
        whatever was decoded before it is returned.
    """
    stf: int | None = None
    counter: int | None = None
    accel: tuple[float, float, float] | None = None
    gyro: tuple[float, float, float] | None = None
    mag: tuple[float, float, float] | None = None
    temp: float | None = None
    quat: tuple[float, float, float, float] | None = None
    status: int | None = None
    unknown = 0

    pos = 0
    end = len(payload)
    while pos + 3 <= end:
        xdi = (payload[pos] << 8) | payload[pos + 1]
        size = payload[pos + 2]
        pos += 3
        if pos + size > end:
            break
        chunk = payload[pos : pos + size]
        pos += size

        try:
            if xdi == XDI_SAMPLE_TIME_FINE and size >= 4:
                stf = struct.unpack(">I", chunk[:4])[0]
            elif xdi == XDI_PACKET_COUNTER and size >= 2:
                counter = struct.unpack(">H", chunk[:2])[0]
            elif xdi == XDI_ACCELERATION and size >= 12:
                accel = struct.unpack(">3f", chunk[:12])
            elif xdi == XDI_RATE_OF_TURN and size >= 12:
                gyro = struct.unpack(">3f", chunk[:12])
            elif xdi == XDI_MAGNETIC_FIELD and size >= 12:
                mag = struct.unpack(">3f", chunk[:12])
            elif xdi == XDI_TEMPERATURE and size >= 4:
                temp = struct.unpack(">f", chunk[:4])[0]
            elif xdi == XDI_QUATERNION and size >= 16:
                quat = struct.unpack(">4f", chunk[:16])
            elif xdi == XDI_STATUS_WORD and size >= 4:
                status = struct.unpack(">I", chunk[:4])[0]
            else:
                unknown += 1
        except struct.error:
            unknown += 1

    return ImuSample(
        sample_time_fine=stf,
        packet_counter=counter,
        accel_ms2=accel,
        gyro_rads=gyro,
        mag_au=mag,
        temperature_c=temp,
        quaternion=quat,
        status_word=status,
        unknown_packets=unknown,
    )
