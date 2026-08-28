"""Serial sensors: Xsens IMU and u-blox GNSS.

A third kind of stream alongside cameras and metrics, deliberately not modelled
as a fake camera. Cameras are hardware-triggered at one shared rate and their
timing question is inter-camera spread; a serial sensor arrives over USB at its
own rate and its timing question is how its internal counter maps onto
``CLOCK_MONOTONIC``. Forcing the second into the first would corrupt the
camera-oriented slot maths in :mod:`blucap.engine.sync_monitor` and would put an
IMU in the GUI's camera table.

Thread contract, identical in shape to the camera path
------------------------------------------------------
One daemon thread per device owns the file descriptor and the framer. It blocks
on ``select``, stamps ``CLOCK_MONOTONIC`` then ``CLOCK_REALTIME`` the instant
``read()`` returns -- the same order as ``CameraPipeline._pad_probe`` -- parses
whole frames, and hands frozen objects to the asyncio loop. The loop owns every
file. No sensor code touches engine state from the thread, and no engine code
touches a port.

No third-party imports
----------------------
Nothing here imports ``pyserial``, GStreamer or anything else outside the
standard library. ``pyserial`` exists on this host only as a system package
visible through ``include-system-site-packages``; declaring it would install a
shadowing copy into the venv for no benefit. The consequence that matters is
that the protocol, framing and timing modules are testable on any machine, with
no hardware and no system packages.

Layering, innermost first
-------------------------
``framing`` `->` ``xsens`` / ``ublox`` `->` ``timefit``  are all **pure**: no
clock, no file, no thread. ``port`` is the only module that performs I/O.
"""

from __future__ import annotations

from blucap.sensors.framing import Frame, FramerStats, UBloxFramer, XBusFramer
from blucap.sensors.port import SerialPort, SerialPortError, read_latency_timer
from blucap.sensors.timefit import Anchor, CounterFit, TimeFit
from blucap.sensors.ublox import GnssFix, GpsTimeInfo
from blucap.sensors.xsens import ImuSample, OutputItem

__all__ = [
    "Frame",
    "FramerStats",
    "XBusFramer",
    "UBloxFramer",
    "SerialPort",
    "SerialPortError",
    "read_latency_timer",
    "CounterFit",
    "TimeFit",
    "Anchor",
    "GnssFix",
    "GpsTimeInfo",
    "ImuSample",
    "OutputItem",
]
