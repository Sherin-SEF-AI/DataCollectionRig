# Troubleshooting

Failure modes actually observed on this rig, their diagnostic signature, and
what fixed them. Ordered roughly by how often they bite.

---

## No `/dev/video*` after an L4T package update

**Signature.** `v4l2-ctl --list-devices` shows only `/dev/media0`. The kernel log
has no `isx031` lines at all, or `isx031_camera.ko` fails to load with
`Unknown symbol`.

Two distinct causes, and they can occur together.

### 1. The device tree was clobbered

An L4T package update overwrites `/boot/tegra234-p3737-0000+p3701-0005-nv.dtb`
— the DTB that `jetson-io` had merged the camera overlay into — with the stock
file, and `nv-update-extlinux` resets `DEFAULT` to the FDT-less entry. Result:
no `isx031` device-tree nodes → no camera platform devices → the sensor driver
never binds.

```bash
# is the overlay live?
ls /proc/device-tree/bus@0/i2c@3180000/tca9548@70    # must exist
grep -E "DEFAULT|FDT|OVERLAYS" /boot/extlinux/extlinux.conf
```

**Fix:** `setup/camera-driver/fix_camera_dtb.sh`. It merges the overlay into a
**separately named** DTB (`...-nv-isx031.dtb`) so a future package update cannot
silently clobber it, then points the `JetsonIO` extlinux entry at that file.
Reboot required.

### 2. The patched kernel modules were replaced

The same update replaces e-con's patched `tegra-camera.ko` and `capture-ivc.ko`
with stock NVIDIA builds. The stock modules do not export `econ_dev_name`,
`econ_err_hand_q`, `econ_frame_err_track`, `econ_stream_monitor` or
`vi5_err_cam_num`, so `isx031_camera.ko` fails on unresolved symbols.

```bash
journalctl -k -b | grep "Unknown symbol"
```

**Fix:** `setup/camera-driver/fix_econ_modules.sh` reinstalls the vendor modules
and verifies the exported symbols are present. Reboot required.

---

## All camera ports fail at the serializer

**Signature.** Every port — both deserializers — fails identically and early:

```
isx031 9-0043:  Issuing CHIP reset for Deserializer ...
isx031 9-0043: Failed writing register ret = -121!        ← EREMOTEIO / I²C NACK
isx031 9-0043: serdes_write_16b_reg:write reg error: reg = 0x10,val = 0x25
isx031 9-0043: serdes_config_init(3651): Failed
isx031 9-0043:  ser_status=f0
isx031: probe of 9-0043 failed with error -5
```

It fails on the *first* serializer register write, before any camera-specific
configuration. Confirm with a direct bus scan:

```bash
i2cdetect -y -r 9     # deserializer 1
i2cdetect -y -r 10    # deserializer 2
i2cdetect -y -r 8     # AON bus: mcu_pwm @ 0x42 should show UU
```

If both mux legs are **completely empty** while `mcu_pwm @ 8-0042` still answers,
the board has power but its GMSL/camera-I²C section does not. This is a hardware
fault, not software: check the deserializer board's own power input and reseat
the Jetson↔deser FFC and the FAKRA coax.

**This is not a software regression.** On this rig the modules loaded cleanly,
the device tree was live, and all eight nodes were instantiated — the sensors
simply did not answer. Both deserializers failed progressively over three days.

### Reconstructing when it started

`/var/log/kern.log` survives reboots and is the fastest way to bound the failure:

```bash
grep -a "isx031" /var/log/kern.log | grep -av "Fixed dependency" \
| awk '{t=$1; hm=substr(t,1,16);
        if ($0 ~ /Probing v4l2/) p[hm]++;
        if ($0 ~ /probe of .* failed/) f[hm]++ }
       END { for (k in p) printf "%s  probed=%d failed=%d  OK=%d\n", k, p[k], f[k], p[k]-f[k] }' \
| sort
```

A healthy boot on this build reads `probed=8 failed=2 OK=6` — the two failures
are deserializer 2 ports A and C, which are unpopulated.

---

## Cameras stream but tuples are not simultaneous

**Signature.** Everything looks healthy — nominal fps, zero drops, CLEAN verdict
— but `measure_sync.py` reports `FREE-RUN (20.4 ms)`.

`frame_sync_mode` reset to 0 on the last reboot. There is no error to notice;
this is the silent data-quality regression the rig is most exposed to.

**Fix:** `./tools/enable_sync.sh`, then re-verify. Gate every session on it.

---

## Cameras starve with frame sync enabled

**Signature.** ~1.2 fps, bursts of 3–4 buffers separated by ~2.5 s stalls,
`ISP frame count = 0` → `Error in ISP, Need to reset` in the kernel log.

SW2 on the deserializer board is set to **external** and nothing is driving
CN12 pin 2. Move SW2 back to internal, or supply a 30 Hz, 1.8 V pulse.
See [frame-sync.md](frame-sync.md) §5.

---

## `not-negotiated` when starting a pipeline

The caps must be pinned exactly:

```
video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1
```

Note the asymmetry that makes this confusing: raw V4L2 **silently clamps** an
out-of-range request — ask `v4l2-ctl` for 2048 wide and you get 1920 back with
no error, so the capture appears to succeed at the wrong size — whereas
GStreamer refuses outright. **The width is 1920. It is never 2048.**

---

## `Signal lost — No input source was detected`

```
WARNING: from element .../GstV4l2Src:v4l2src0: Signal lost
../sys/v4l2/gstv4l2src.c(693): gst_v4l2src_query_preferred_size ():
No input source was detected - video frames invalid
```

On this platform this is **benign**. `gstv4l2src` queries an input-source concept
the Tegra driver does not implement and reports the empty answer as "signal
lost". Frames captured alongside it are valid, correctly exposed images.

A genuinely dead camera fails differently: no frames at all, or the pipeline
never leaves PREROLL.

The one case where it is *not* benign is the cold-boot frame-sync failure, where
it appears together with zero frames and a restart storm.

---

## `Device or resource busy`

A V4L2 node can be opened by one process at a time. Find the holder:

```bash
fuser /dev/video0
systemctl is-active blucap-engine     # stop it before manual captures
```

`gpsd` similarly claims `/dev/ttyACM0`; use `gpspipe` rather than reading the
port directly.

---

## GNSS will not fix

Do not assume "indoors". Check `UBX-MON-RF` — an `antStatus=OK` with a pinned-low
`agcCnt` and a high `jamInd` means broadband interference, most often the USB 3
hub the receiver is plugged into. See [sensors.md](sensors.md) §2.

---

## PPS shows no pulses

```bash
cat /sys/class/pps/pps1/assert       # counter should advance once per second
grep pps /proc/interrupts            # count should advance
```

Check in this order:

1. `/sys/class/pps/*/name` — if it says `ktimer`, that is the kernel's fake test
   source, not your receiver.
2. Does the receiver have a fix? With `CFG-TP-LEN_TP1 = 0` there is **no pulse
   at all** while unlocked.
3. Is the IRQ registered but at zero? Then the pin is armed and nothing is
   arriving — wiring, or pinmux. See [sensors.md](sensors.md) §3.
