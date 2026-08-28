# Sensors — IMU, GNSS and PPS

Configuration, verification commands and measured status for the two serial
sensors and the pulse-per-second line.

---

## 1. Xsens IMU

**Device:** `/dev/ttyUSB0` — FTDI (`ftdi_sio`), VID:PID `2639:0300`.
Identify it by serial rather than by node number:

```bash
udevadm info -q property -n /dev/ttyUSB0 | grep ID_SERIAL
#   ID_SERIAL=Xsens_Motion_Tracker_Dev._Board_<serial>
```

**Protocol:** Xbus / MTData2. Packets are `FA FF <MID> <LEN> <payload> <CK>`,
with `LEN=0xFF` signalling a 16-bit extended length. The checksum is a one-byte
sum over everything from the bus ID to the checksum inclusive, which must be
zero.

### Verified status

```
IMU: 453 pkts in 4.5s -> 99.6 Hz
  PacketCounter    len=2
  SampleTimeFine   len=4
  Acceleration     len=12 = (-1.441,+1.655,+9.572)
  RateOfTurn       len=12 = (+0.000,-0.000,+0.002)
  StatusWord       len=4  = 0x00000003 SelfTest=1 FilterValid=1 SyncIn=0 SyncOut=0
  counter 12574->13026, 453 samples, 0 gaps
```

100 Hz, zero counter discontinuities, self-test passed, filter valid,
|a| = 9.83 m/s².

### Open items

* `SyncIn=0, SyncOut=0` — the IMU is free-running. It is aligned to the cameras
  by host timestamp only, not by a hardware sync line.
* The stream carries no orientation (quaternion/Euler), no magnetometer and no
  UTC field. Only `PacketCounter`, `SampleTimeFine`, `Acceleration`,
  `RateOfTurn` and `StatusWord` are enabled.

---

## 2. GNSS

**Device:** `/dev/ttyACM0` — CDC-ACM, VID:PID `1546:01a9` (u-blox).
Outputs NMEA by default; UBX is used for configuration and diagnostics.

`gpsd` claims the port when running, so raw reads will fail with
`Device or resource busy`. Query through `gpspipe` instead:

```bash
gpspipe -w -n 20 | grep -E '"class":"(TPV|SKY)"'
```

### Verified status

```
TPV: mode=3 (3D)  alt=898.1 m
SKY: 55 seen, 25-27 used, hdop=0.61
     top C/N0: 50, 50, 47, 43, 42, 42 dB
```

### Diagnosing a receiver that will not fix

`UBX-MON-RF` (class `0x0A`, id `0x38`) is the fastest way to separate "no
antenna" from "antenna present but swamped":

| field | healthy | interference |
|---|---|---|
| `antStatus` | `OK` | `OK` (unchanged — this is the trap) |
| `antPower` | `ON` | `ON` (unchanged) |
| `agcCnt` | mid-range of 0–8191 | pinned low |
| `jamInd` | low | high (→ 255) |

A low AGC count with a high jamming indicator means the front end is turning its
gain *down* because input power is high — broadband interference, not a weak
sky. Observed on this rig at `agcCnt=41/8191, jamInd=190/255` with zero
satellites tracked while the receiver was plugged into a USB 3.0 hub. USB 3
SuperSpeed noise sits directly on GPS L1 at 1.575 GHz. Moving the receiver off
the USB 3 hub and the antenna to open sky resolved it.

---

## 3. PPS — configured, not yet working

### Receiver side

The F9P timepulse is configured correctly:

| key | value |
|---|---|
| `CFG-TP-TP1_ENA` | 1 |
| `CFG-TP-PERIOD_TP1` / `PERIOD_LOCK_TP1` | 1 000 000 µs (1 Hz) |
| `CFG-TP-LEN_TP1` (unlocked) | **0 µs** |
| `CFG-TP-LEN_LOCK_TP1` (locked) | 100 000 µs |
| `CFG-TP-USE_LOCKED_TP1` | 1 |
| `CFG-TP-ALIGN_TO_TOW_TP1` | 1 |
| `CFG-TP-POL_TP1` | 1 (rising) |

Note `LEN_TP1 = 0`: **while unlocked the receiver emits no pulse at all.** This
is by design, but it means PPS cannot be tested until the receiver has a fix.

`UBX-TIM-TP`, `UBX-NAV-PVT` and `UBX-NAV-TIMEGPS` are all disabled on USB. For
timing work `TIM-TP` should be enabled — it identifies which second each pulse
belongs to.

### Host side

An overlay binds `pps-gpio` to 40-pin header **pin 7**, which is
`soc_gpio33_pq6` — line 106 `PQ.06`:

```
/boot/extlinux/extlinux.conf:
  OVERLAYS .../tegra234-p3737-camera-overlay_ecam_isx031.dtbo,/boot/pps-gpio-pin7.dtbo
```

```bash
gpioinfo | grep pps
#   line 106: "PQ.06"  "pps-gpio"  input  active-high [used]

cat /sys/class/pps/pps1/name     # pps-gpio.-1
```

> **`/dev/pps0` is not the GNSS.** It is `pps-ktimer`, the kernel's synthetic
> 1 Hz test source. Binding anything to it produces beautiful and entirely
> fictitious synchronisation. Always check `/sys/class/pps/*/name` and reject
> `ktimer`.

### Current status: zero edges

```
/proc/interrupts:
144:  0 0 0 0 0 0 0 0 0 0 0 0   2200000.gpio 106  Edge   pps-gpio.-1

/sys/class/pps/pps1/assert = 0.000000000#0
```

The interrupt is registered and edge-armed but has **never fired**, including
while the receiver held a 3D fix. The break is between the F9P TIMEPULSE pin and
header pin 7. Two candidates:

1. **Wiring** — TIMEPULSE not landing on pin 7, or no shared ground.
2. **Pinmux** — `pps-gpio-pin7.dtbo` declares only `compatible`, `gpios` and
   `status`, with no pinmux fragment, and `exp-header-pinmux` is absent from the
   live device tree. Pin 7's default function is `extperiph4_clk`, an *output*.
   If the pad was never switched to GPIO input with its input buffer enabled,
   nothing will be seen no matter what is driven at it.

### Consequence

`chrony` has no `refclock` line and disciplines from network NTP only. Observed
drift across one session: ±136 µs on a stratum-3 source, degrading to ±1.5 ms on
stratum 5. Inter-camera alignment is unaffected — that rides a shared local
clock — but absolute UTC and cross-vehicle fusion inherit that jitter.

Nothing consumes `/dev/pps1` today.
