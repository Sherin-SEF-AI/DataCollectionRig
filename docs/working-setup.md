# STURDeCAM31 6-Camera Setup — Working Configuration

**Captured 2026-07-10, all 6 cameras verified streaming.** This is the exact
recipe to reproduce on a reflash or a second vehicle.

---

## 1. Platform (must match the driver package)

| | |
|---|---|
| Board | NVIDIA Jetson AGX Orin Developer Kit (64GB) |
| Board TNSPEC | `3701-501-0005-G.0-1-1-jetson-agx-orin-devkit-` (P3701-0005) |
| L4T | **R39.2.0** (`nvidia-l4t-core 39.2.0-20260601141651`) |
| JetPack | **7.2** |
| Kernel | `6.8.12-1021-tegra` |
| OS | Ubuntu 24.04.4 LTS (aarch64) |

The e-con driver package is version-locked to L4T **and** kernel. If either
changes, get the matching package — these `.ko` files will not load otherwise.

## 2. e-con driver package

- **Archive:** `STURDeCAM31_CUOAGX_CXLC_AT_JETSON-AGX-ORIN_L4T39.2.0_29-Jun-2026_R03_RC4.tar.gz`
  (from the `JP7.2_L4T39.2.0` folder of the STURDeCAM31 deliverables zip).
- Product: **STURDeCAM31_CUOAGX_CXLC_AT**, deserializer board
  **e-CAM_CUOAGX_DESER_8** (two 4-camera deserializers, 8 ports total).
- All modules built `vermagic 6.8.12-1021-tegra ... modversions`.

### Install (target-side, no host flashing)

```bash
cd .../STURDeCAM31_..._L4T39.2.0_..._R03/
sudo ./install_binaries.sh 1        # trailing 1 = skip auto-reboot
```

**Two install-time bugs had to be fixed by hand** (both are one-time; see the
sibling scripts in this folder):

1. **jetson-io DTB path** — `install_binaries.sh` calls
   `config-by-hardware.py`, which fails with `No DTB found` because jetson-io
   looks in `/boot/dtb` but L4T 39 puts base DTBs directly in `/boot`. Fix:
   `sudo bash fix-jetson-io.sh` (patches `board.py`; **reverts on any
   `nvidia-l4t-jetson-io` update** — re-run if camera overlays stop configuring).
2. **Installer aborts on `source ~/.bashrc`** (`set -u` + `$PS1`). Everything
   before that point installs fine; the two remaining steps are done by
   `sudo bash finish-install.sh` (installs `e-multicam.elf`, writes `/etc/modules`).

### What the install places

| Item | Path |
|---|---|
| Sensor driver | `/lib/modules/6.8.12-1021-tegra/updates/isx031_camera.ko` |
| Frame-sync MCU driver | `.../updates/mcu_pwm.ko` |
| Patched tegra-camera / capture-ivc | `.../updates/drivers/.../{tegra-camera,capture-ivc}.ko` |
| DT overlay | `/boot/tegra234-p3737-camera-overlay_ecam_isx031.dtbo` |
| ISP firmware / lens table | `/usr/lib/firmware/ISX031_*.bin`, `lens_id_configuration.csv` |
| Autoload list | `/etc/modules` → `mcu_pwm`, `isx031_camera`, `nvgpu` |

`/etc/modules` deliberately **omits** e-con's `bluedroid_pm` and `nvhost_vi`
(neither exists on Orin; listing them fails `systemd-modules-load.service`).

## 3. Device tree

Overlay applied via `/boot/extlinux/extlinux.conf` (label `JetsonIO`, set DEFAULT):

```
FDT      /boot/tegra234-p3737-0000+p3701-0005-nv.dtb
OVERLAYS /boot/tegra234-p3737-camera-overlay_ecam_isx031.dtbo
```

Overlay name `Jetson Camera STURDeCAM31`, compatible
`nvidia,p3737-0000+p3701-0005`. Declares 8 sensor slots + a TCA9548 mux.
Verify it is live: the node
`/proc/device-tree/bus@0/i2c@3180000/tca9548@70` must exist.

## 4. I²C / GMSL topology

```
i2c-2 ── TCA9548 mux @ 0x70
          ├─ leg 0 → i2c-9  = Deserializer #1 → ports A B C D @ 0x43 0x44 0x45 0x46
          └─ leg 1 → i2c-10 = Deserializer #2 → ports A B C D @ 0x43 0x44 0x45 0x46
i2c-8 (31e0000.i2c, AON) ── mcu_pwm @ 0x42   (frame-sync pulse generator)
```

Each camera: **4-lane MIPI**, 30 fps default. Sensor address encodes its port:
`bus 9/10` = deserializer 1/2, `0x43/44/45/46` = port A/B/C/D.

## 5. Enumeration (`v4l2-ctl --list-devices`)

```
NVIDIA Tegra Video Input Device (platform:tegra-capture-vi):
	/dev/media0
vi-output, isx031 9-0043  (platform:tegra-capture-vi:0):  /dev/video0  /dev/video1
vi-output, isx031 9-0045  (platform:tegra-capture-vi:2):  /dev/video2  /dev/video3
vi-output, isx031 10-0044 (platform:tegra-capture-vi:4):  /dev/video4
vi-output, isx031 10-0046 (platform:tegra-capture-vi:5):  /dev/video5
```

### Physical camera map (current build)

| /dev/video | Sensor (bus-addr) | Deser | Port | Lens | ISP boot data |
|---|---|---|---|---|---|
| **video0** | `9-0043`  | #1 | A | WIDE 128.7° | `3.1.2.1` (FQ) |
| **video1** | `9-0044`  | #1 | B | WIDE 128.7° | `3.1.2.1` (FQ) |
| **video2** | `9-0045`  | #1 | C | WIDE 128.7° | `3.1.2.1` (FQ) |
| **video3** | `9-0046`  | #1 | D | WIDE 128.7° | `3.1.2.1` (FQ) |
| **video4** | `10-0044` | #2 | B | NARROW 54°* | none (v0)** |
| **video5** | `10-0046` | #2 | D | NARROW 54°* | none (v0)** |

Deserializer #2 ports A (`10-0043`) and C (`10-0045`) are **empty**; they log
`serdes_config_init Failed / -5` on every probe — expected, not a fault.

> \* **Lens type is INFERRED, not measured.** The narrow pair report no boot
> data, so the driver cannot confirm lens type. The label is based on which
> deserializer they were plugged into, corroborated by visual evidence (straight
> lines vs. barrel distortion). A controlled FOV/grid measurement was never run.
>
> \*\* The two narrow cameras shipped with **no ISP boot data** (`flash version
> 0`), so they fall back to generic tuning `ISX031_STURDeCAM31_0.0.0.0.bin`
> instead of the narrow patch `3.1.1.3.bin` (lens id `FS`). They stream fine but
> lens shading/distortion tuning is wrong, and every probe rewrites NOR flash.
> **Open item for e-con support.**

### ⚠️ `/dev/videoN` is NOT stable

Nodes are numbered in **probe order** and shift when any camera fails to probe
(observed 3× in one session). `/dev/v4l/by-path` tracks the same unstable index.
**Resolve cameras by the `isx031 <bus>-<addr>` card name**, not the node number:

```bash
v4l2-ctl -d /dev/video0 --info | grep 'Card type'   # → vi-output, isx031 9-0043
```

A udev rule keyed on `<bus>-<addr>` → persistent `/dev/cam-*` names is the
robust fix for a capture pipeline (not yet installed).

## 6. Format & frame rate (verified)

- **Pixel format:** `UYVY` (4:2:2). Also offers `NV16`.
- **Resolutions:** `1920x1536` (native, 3.01 MP) and `1920x1080`, each at **30
  and 60 fps**. Default `1920x1536 @ 30`.
- **Measured:** all 6 concurrent @ 1920x1536 UYVY = **30.05 fps, 0 dropped
  frames**, 0 VI resets/timeouts. Aggregate ≈ **1.06 GB/s** over CSI. Solo == concurrent.
- Note: measure fps with GStreamer `fpsdisplaysink` (counts delivered frames).
  Do **not** use `v4l2-ctl --stream-to=...`; its per-frame fwrite drags the
  apparent rate to ~29.2 and is a measurement artifact.

Per-camera single-stream test: all 6 → `rc=0, 30 frames, 2.3 s`. **PASS.**

## 7. Hardware frame-sync / trigger — TESTED 2026-07-10

Two separate facts, both measured (v4l2 EOF timestamps, `CLOCK_MONOTONIC`,
verified real hardware time: interval jitter ~0.8µs, not nominal):

### (a) The explicit trigger sync (`frame_sync_mode`) does NOT work as-is

Setting `v4l2-ctl -d /dev/videoN -c frame_sync_mode=1` on all sensors **stalls
the stream**: frames stop, `ts` goes to `0.000000`, sequence numbers cycle
`1,0,2,3,4` (STREAMON → timeout → restart), ~1 fps of garbage. The sensors wait
for a trigger pulse that never reaches them. Reverting to `frame_sync_mode=0`
immediately restores clean 30 fps on all 6.

The internal generator IS running (`mcu_pwm 8-0042`: `PWM_Freq: 30, PWM_Pulse:
2`, re-armed each streamon) — so the pulse is generated but not routed to the
sensors' trigger input. Most likely the board **SW2 switch** is set to
*external* (waiting on CN12 pin 2, nothing wired), or internal routing needs
e-con guidance. **This is a hardware/e-con item, not fixable in software.**
Do NOT enable `frame_sync_mode` in production until the trigger source is sorted.

### (b) The cameras are ALREADY frequency-locked (usably close)

Even with `frame_sync_mode=0`, over a 30 s / 900-frame capture:

| pair | phase offset | drift |
|---|---|---|
| video1 vs video0 (same deser) | +12.79 → +12.81 ms | **+0.001 ms/s** |
| video4 vs video0 (cross deser) | +13.25 → +13.28 ms | **+0.001 ms/s** |

Near-zero drift = the sensors share a common clock (distributed over GMSL by the
deserializer), so they run at *identical* frame rate with a **fixed, non-drifting
~13 ms inter-camera phase offset**. Corresponding frames stay pairable
indefinitely; the offset does not wander.

**Practical bottom line:** you do NOT have <1 ms Start-of-Frame alignment (that
needs the trigger in (a) working). But you DO have stable frequency lock with a
constant sub-half-frame offset — adequate for pairing frames across cameras in
most perception tasks. For true SOF sync (fast motion, cross-camera stereo),
fix the trigger path first.

Current state on disk: `frame_sync_mode = 0` on all 6 (reverted after testing).

## 8. Operational rules (learned the hard way)

- **To re-enumerate cameras (hot-plug, or port A missing): REBOOT.** Do not
  `modprobe -r/-modprobe` — port A (`9-0043`) loses a race with its own
  deserializer chip-reset on reload and drops out. It comes up clean on every
  cold boot.
- **NEVER write to `/sys/bus/i2c/drivers/isx031/{bind,unbind}`** — it null-derefs
  in `isx031_probe` and **panics the kernel** (verified; forced a hard reset).
- **Never `kill -9` a streaming pipeline** — skips `VIDIOC_STREAMOFF`, wedges the
  sensor MCU (`Error in ISP, Need to reset`). Stop with SIGINT
  (`pkill -INT -x gst-launch-1.0`). If wedged, reboot.
- **Viewing:** `bash ~/econ-setup/view-all-cams.sh` (auto-detects nodes, one
  window, labels by sensor addr). Vendor apps: `ecam_tk1_guvcview` (one cam,
  GUI), `e-multicam.elf` (all cams + record; interactive TUI, needs a terminal).

## 9. Open items

1. **Narrow cameras have no ISP boot data** → generic tuning + NOR rewrite each
   probe. Needs e-con. (video4/video5.)
2. **Lens type never rigorously measured** — wide/narrow labels are inferred.
3. **Node numbering not persistent** — add a udev rule before relying on
   `/dev/videoN` in production.
4. **Hardware frame-sync not enabled** — do it if you need cross-camera time sync.
