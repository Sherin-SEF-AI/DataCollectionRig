# Hardware overview

Bill of materials, bus topology, boot chain and the identity of every device on
the rig.

---

## 1. Bill of materials

| Component | Part | Interface |
|---|---|---|
| Compute | NVIDIA Jetson AGX Orin 64 GB Developer Kit (P3701-0005 / P3737-0000) | — |
| Deserializer | e-CAM_CUOAGX_DESER_8 | CSI + I²C to the Orin, 8 × MATE-AX FAKRA II |
| Cameras ×6 | e-con STURDeCAM31_CUOAGX_CXLC_AT | GMSL2 over coax (power + data + control) |
| Image sensor | Sony ISX031-AAQV-W, 1/2.42", 3.01 MP | 4-lane MIPI per camera |
| Lens — wide ×4 | `FQ` | ~128.7° horizontal |
| Lens — narrow ×2 | `FS` | ~54° horizontal |
| IMU | Xsens MTi-3-8A7G6 | USB (FTDI) → `/dev/ttyUSB0` |
| GNSS | u-blox F9P | USB (CDC-ACM) → `/dev/ttyACM0`, TIMEPULSE → header pin 7 |

Camera output is 1920×1536 UYVY at 30 fps. The module is IP69K-rated in an
aluminium enclosure; coax is available in 3 m and 15 m.

**Platform:** JetPack 7.2 / L4T R39.2.0 (`nvidia-l4t-core 39.2.0`),
Ubuntu 24.04.4 LTS aarch64, kernel `6.8.12-1021-tegra`, Python 3.12,
GStreamer 1.24.2.

> The e-con driver package is version-locked to **both** L4T and the kernel. If
> either changes, the `.ko` files will not load — get the matching package.

---

## 2. I²C topology

```
i2c-2  (3180000.i2c) ── TCA9548 mux @ 0x70
                          ├─ leg 0 → i2c-9   Deserializer 1 → ports A B C D @ 0x43 0x44 0x45 0x46
                          └─ leg 1 → i2c-10  Deserializer 2 → ports A B C D @ 0x43 0x44 0x45 0x46

i2c-8  (31e0000.i2c, AON) ── mcu_pwm @ 0x42     frame-sync pulse generator
                          └─ rt5640 @ 0x1c      audio codec (unrelated)
```

A sensor's I²C address encodes its physical port: the **bus** selects the
deserializer, the **address** selects port A/B/C/D. This is what makes
`ATTR{name}` a stable identity for udev.

Verify the mux is live — this node must exist:

```bash
ls /proc/device-tree/bus@0/i2c@3180000/tca9548@70
```

### Expected bus scan

```bash
i2cdetect -y -r 9
40: 40 41 42 UU UU UU UU -- ...      # UU = sensor driver bound at 0x43-0x46
70: UU -- -- -- -- -- -- --          # the mux itself
```

`mcu_pwm` on the AON bus reports its firmware and PWM parameters at probe:

```
mcu_pwm 8-0042: Current Firmware Version - (11PWM0GMSLXXX...)
mcu_pwm 8-0042: MCU PWM Driver Load Success
mcu_pwm 8-0042: PWM_Freq: 30
```

---

## 3. Camera identity map

| `/dev/video` | `ATTR{name}` | deser | port | lens | symlink |
|---|---|---|---|---|---|
| video0 | `vi-output, isx031 9-0043` | 1 | A | wide (FQ) | `cam_front_wide` |
| video1 | `vi-output, isx031 9-0044` | 1 | B | wide (FQ) | `cam_left` |
| video2 | `vi-output, isx031 9-0045` | 1 | C | wide (FQ) | `cam_right` |
| video3 | `vi-output, isx031 9-0046` | 1 | D | wide (FQ) | `cam_rear_wide` |
| video4 | `vi-output, isx031 10-0044` | 2 | B | narrow (FS) | `cam_front_narrow` |
| video5 | `vi-output, isx031 10-0046` | 2 | D | narrow (FS) | `cam_rear_narrow` |

Deserializer 2 ports A (`10-0043`) and C (`10-0045`) are **unpopulated**. They
log `serdes_config_init Failed / -5` on every boot; this is expected.

The **lens role** column is read from the sensor by the driver
(`Lens identifier: FQ` / `FS`) and is trustworthy. The **position** half of the
symlink names is assigned by convention and is *not* verified — see
[camera-device-mapping.md](camera-device-mapping.md).

> `/dev/videoN` numbering is **not stable**. Plugging in any other V4L2 device
> (a USB webcam) renumbers the cameras. Always address them through
> `/dev/cam_*`.

---

## 4. Boot chain

```
/boot/extlinux/extlinux.conf
  DEFAULT JetsonIO
  LABEL JetsonIO
    LINUX    /boot/Image
    FDT      /boot/tegra234-p3737-0000+p3701-0005-nv-isx031.dtb
    OVERLAYS /boot/tegra234-p3737-camera-overlay_ecam_isx031.dtbo,/boot/pps-gpio-pin7.dtbo
```

The `FDT` is a **separately named** DTB with the camera overlay already merged
in. This is deliberate: `jetson-io` merges into
`tegra234-p3737-0000+p3701-0005-nv.dtb`, which an L4T package update overwrites
with the stock file, silently removing every camera node. Merging into a name
L4T does not own makes the rig immune to that. See
[troubleshooting.md](troubleshooting.md).

Modules autoload via `/etc/modules`:

```
mcu_pwm
isx031_camera
nvgpu
```

`bluedroid_pm` and `nvhost_vi` from the vendor list are deliberately omitted —
neither exists on Orin and listing them fails `systemd-modules-load.service`.
`nvhost_vi5` autoloads on its own.

---

## 5. Serial and timing devices

| Device | Node | Identity |
|---|---|---|
| Xsens IMU | `/dev/ttyUSB0` | `ftdi_sio`, `2639:0300`, match on `ID_SERIAL` |
| u-blox GNSS | `/dev/ttyACM0` | `cdc_acm`, `1546:01a9` |
| GNSS PPS | `/dev/pps1` | `pps-gpio` on header pin 7 = `soc_gpio33_pq6` = line 106 `PQ.06` |
| Kernel test PPS | `/dev/pps0` | **`ktimer` — synthetic, not a real source** |
| Tegra nvpps | `/dev/nvpps0` | `c6a0000.nvpps`, Ethernet-PTP/TSC mode, **no GPIO input** |

Both `/dev/pps0` and `/dev/nvpps0` exist on a stock system and neither carries
GNSS time. Always resolve a PPS source by reading `/sys/class/pps/*/name` and
rejecting `ktimer`.

---

## 6. External trigger connector (CN12)

On the deserializer board, for driving frame sync from an external source.

| Pin | Signal | Description |
|---|---|---|
| 1 | `VCC_1P8` | 1.8 V power |
| 2 | `EXT_TRIG` | **External trigger input — 1.8 V logic** |
| 3 | `D1_MFP6` | GMSL mode configuration, deserializer 1 |
| 4 | `D2_MFP6` | GMSL mode configuration, deserializer 2 |
| 5 | `EXT_GPIO` | External GPIO |
| 6 | `GND` | Ground |

**SW2** selects internal vs external trigger source. It is a physical slide
switch with no software equivalent; the default position is internal.

Readout-trigger synchronisation is supported **only at 30 Hz** in 30 fps mode.
See [frame-sync.md](frame-sync.md) §5.
