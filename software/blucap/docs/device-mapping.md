# Camera device mapping

How the six GMSL2 cameras are identified, why the obvious identification method
is wrong, and the procedure an installer follows to confirm which physical
camera is which.

**Read this before the first collection on any new unit.**

---

## 1. Status of the shipped mapping

| Property | Status | Basis |
|---|---|---|
| Six cameras exist and stream 1920x1536 @ 30 fps | **VERIFIED** | captured frames from all six |
| Each camera has a unique, stable `ATTR{name}` | **VERIFIED** | `udevadm info -a` on all six |
| `wide` vs `narrow` role per camera | **OBSERVED** (qualitative) | side-by-side field-of-view comparison, §5 |
| **Mounting position on the vehicle** | **UNVERIFIED** | assigned by convention only |

"OBSERVED" is not "measured", and the distinction is kept deliberately. Two
frames placed side by side settle wide-versus-narrow beyond reasonable doubt,
but no controlled FOV or grid measurement has ever been run on this rig, so no
angle in this document is a measured quantity. See §5 for what the evidence
actually is.

The shipped `position:` values in `/etc/blucap/config.yaml` and the shipped
`SYMLINK+=` names in `/etc/udev/rules.d/99-blucap-cameras.rules` are **assigned
in ascending I2C address order**. That is a convention. Nobody has confirmed
which camera looks forward and which looks left.

**Why this matters more than it looks like it does.** A wrong position mapping
produces video that is flawless in every measurable way — correct resolution,
correct timing, no dropped frames, a clean manifest — and silently mislabelled.
Nothing downstream can detect it. It surfaces, if ever, when a perception model
trained on the data behaves as if the world is mirrored, long after the campaign
has ended and the vehicle has been re-purposed.

Run the procedure in §6 before collecting.

---

## 2. What the hardware actually looks like

Verbatim from the target rig, 2026-07-31 (JetPack 7.2, L4T R39.2.0,
kernel 6.8.12-1021-tegra, `nvidia-l4t-camera` 39.2.0-20260601141651).

### `v4l2-ctl --list-devices`

```
NVIDIA Tegra Video Input Device (platform:tegra-capture-vi):
	/dev/media0

vi-output, isx031 9-0043 (platform:tegra-capture-vi:0):
	/dev/video0
	/dev/video1

vi-output, isx031 9-0045 (platform:tegra-capture-vi:2):
	/dev/video2
	/dev/video3

vi-output, isx031 10-0044 (platform:tegra-capture-vi:4):
	/dev/video4

vi-output, isx031 10-0046 (platform:tegra-capture-vi:5):
	/dev/video5
```

**Read that output carefully, because it is actively misleading.**

There are six cameras, but only **four** groups. `v4l2-ctl` groups devices by
`bus_info`, and it labels each group with the card name of the *first* device in
it. So the listing appears to say:

* `/dev/video0` and `/dev/video1` are both "isx031 9-0043" — **they are not**;
* `/dev/video2` and `/dev/video3` are both "isx031 9-0045" — **they are not**.

In reality `/dev/video1` is `9-0044` and `/dev/video3` is `9-0046`. The grouping
is an artefact of the shared bus path, not a statement about the sensors. An
installer who trusts this output will conclude there are four cameras, or will
map two pairs of cameras onto one identity each.

### The real per-device identity

`Card type` from `v4l2-ctl -d /dev/videoN --info`, which is the same string as
`ATTR{name}`:

| Node | `ATTR{name}` / Card type | `Bus info` | `ATTR{index}` | Lens (§5) |
|---|---|---|---|---|
| `/dev/video0` | `vi-output, isx031 9-0043` | `platform:tegra-capture-vi:0` | 0 | wide |
| `/dev/video1` | `vi-output, isx031 9-0044` | `platform:tegra-capture-vi:0` | 10 | wide |
| `/dev/video2` | `vi-output, isx031 9-0045` | `platform:tegra-capture-vi:2` | 12 | wide |
| `/dev/video3` | `vi-output, isx031 9-0046` | `platform:tegra-capture-vi:2` | 14 | wide |
| `/dev/video4` | `vi-output, isx031 10-0044` | `platform:tegra-capture-vi:4` | 16 | narrow |
| `/dev/video5` | `vi-output, isx031 10-0046` | `platform:tegra-capture-vi:5` | 18 | narrow |

Driver name is `tegra-video` and driver version `6.8.12` on every node. The
kernel module is `isx031_camera` (note: `modinfo isx031` fails — the module name
has the `_camera` suffix).

`/dev/videoN` numbering itself is **not** stable. It reflects probe order and
can change across a reboot, a GMSL re-train, or a driver update. Never put
`/dev/videoN` in a config file.

### Advertised formats

Identical on all six nodes:

```
	[0]: 'UYVY' (UYVY 4:2:2)
		Size: Discrete 1920x1536
			Interval: Discrete 0.033s (30.000 fps)
			Interval: Discrete 0.017s (60.000 fps)
		Size: Discrete 1920x1080
			Interval: Discrete 0.033s (30.000 fps)
			Interval: Discrete 0.017s (60.000 fps)
	[1]: 'NV16' (Y/UV 4:2:2)
		Size: Discrete 1920x1536
			...
```

Two sizes, two rates, nothing else. **Width is always 1920.**

---

## 3. Why the bus path cannot be used — the real trap

The natural-looking udev match is the parent bus path (`ATTRS{...}` on
`platform:tegra-capture-vi:N`) or `ENV{ID_PATH}`. **Both are wrong, and both
produce a rule set that looks like it works.**

From the table above:

```
  vi:0  <- shared by /dev/video0 AND /dev/video1
  vi:2  <- shared by /dev/video2 AND /dev/video3
  vi:4  <- /dev/video4
  vi:5  <- /dev/video5
```

A rule matching `vi:0` fires for **both** `video0` and `video1`. Both get the
same symlink; whichever udev processes last wins. The result is
non-deterministic per boot, and two cameras end up with no symlink at all.

`ENV{ID_PATH}` is worse. Measured on all six devices:

```
$ udevadm info -q property -n /dev/video0 | grep ID_PATH
ID_PATH=platform-tegra-capture-vi
ID_PATH_TAG=platform-tegra-capture-vi
```

It is the identical string `platform-tegra-capture-vi` for **all six** devices,
with no index whatsoever. A rule keyed on it matches everything.

The stock persistent link is similarly useless for identity:
`/dev/v4l/by-path/platform-tegra-capture-vi-video-index0`. The `indexN` suffix
does distinguish the nodes, but it encodes `ATTR{index}` (0, 10, 12, 14, 16, 18)
— a driver-internal registration counter with no documented stability guarantee
across a driver update.

### What is used instead

`ATTR{name}` on `SUBSYSTEM=="video4linux"`. It embeds the sensor's **I2C bus and
address** (`9-0043` = bus 9, address 0x43), which is a property of how the
hardware is physically wired: which deserializer channel, which sensor. It does
not change with probe order, reboot, or node renumbering.

### `udevadm info -a -n /dev/video0` (verbatim)

```
  looking at device '/devices/platform/tegra-capture-vi/video4linux/video0':
    KERNEL=="video0"
    SUBSYSTEM=="video4linux"
    DRIVER==""
    ATTR{dev_debug}=="0"
    ATTR{index}=="0"
    ATTR{name}=="vi-output, isx031 9-0043"
    ATTR{power/control}=="auto"
    ATTR{power/runtime_active_time}=="0"
    ATTR{power/runtime_status}=="unsupported"
    ATTR{power/runtime_suspended_time}=="0"

  looking at parent device '/devices/platform/tegra-capture-vi':
    KERNELS=="tegra-capture-vi"
    SUBSYSTEMS=="platform"
    DRIVERS=="tegra-camrtc-capture-vi"
    ATTRS{driver_override}=="(null)"
    ...
```

Note the parent device is `tegra-capture-vi` with **no per-camera index** in its
path — which is precisely why walking up to the parent gives you nothing usable.
`ATTR{name}` on the device itself is the only discriminator.

Dump all six at once:

```bash
for d in /dev/video[0-5]; do
  printf '%-14s ' "$d"
  udevadm info -a -n "$d" | grep -m1 'ATTR{name}'
done
```

---

## 4. The udev rules

Each rule matches one sensor address and creates one stable symlink:

```
SUBSYSTEM=="video4linux", ATTR{name}=="vi-output, isx031 9-0043", SYMLINK+="cam_front_wide", GROUP="video", MODE="0660"
```

`GROUP="video"`, `MODE="0660"` is what lets the engine capture: it runs as
`User=blucap` with `SupplementaryGroups=video`, and that group membership is its
only privilege. The `99-` prefix runs these after the stock
`60-persistent-v4l.rules`, so our `SYMLINK+=` adds to the by-path links rather
than racing them.

After editing:

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux --action=change
sudo udevadm settle
ls -l /dev/cam_*
```

---

## 5. Wide vs narrow — it cannot be probed, only observed

This build is **4x wide + 2x narrow** e-con STURDeCAM31.

Both variants use the **same** Sony ISX031 sensor behind the **same** driver.
They report byte-identical V4L2 attributes: same `ATTR{name}` format, same
driver name and version, same advertised formats and frame rates. The lens is
passive optics in front of an identical sensor. **There is no register, EEPROM
field or V4L2 control exposed on this platform that distinguishes them.** Any
tool that claims to auto-detect the lens is guessing.

It can, however, be *observed*. Frames captured from all six channels pointed at
the same scene, compared side by side:

| Deserializer | Addresses | Observation | Conclusion |
|---|---|---|---|
| A (I2C bus 9) | 9-0043, 9-0044, 9-0045, 9-0046 | heavy barrel distortion; ceiling lines strongly curved; whole room in frame | **4x wide** |
| B (I2C bus 10) | 10-0044, 10-0046 | visibly magnified; near-straight lines; a single desk fills the frame | **2x narrow** |

The lens split follows the deserializer cleanly, which matches the documented
harness build. The `role:` values in the shipped config reflect this
observation, and the position assignment is constrained by it — a narrow camera
is never assigned to a wide slot.

The distinction is unmistakable when two frames are placed side by side. If you
are unsure which you are looking at, you are looking at only one of them.

### What the evidence for this actually is

So that a future maintainer can re-check the claim instead of trusting it:

* **A six-camera contact sheet** from a real recording on this rig,
  `~/econ-setup/data/session_20260730_140854/qc_contact_sheet.png`, one panel
  per sensor address. The four bus-9 panels show the curved ceiling lines and
  room-filling coverage of a wide lens; the two bus-10 panels are visibly
  magnified with near-straight lines. The split is obvious at a glance.
* **The rig build notes**, `~/econ-setup/WORKING-SETUP.md`, which record the
  harness as deserializer #1 (bus 9) = 4x wide and deserializer #2 (bus 10) =
  2x narrow, and quote the vendor figures **128.7°** and **54°** for the two
  STURDeCAM31 variants.

Both are consistent, and both are qualitative or vendor-quoted. Those notes
state plainly that "lens type is INFERRED, not measured" and that a controlled
FOV/grid measurement was never run. Nothing here contradicts that: **treat the
128.7°/54° figures as vendor specifications, not as anything this rig has
measured.** If a project ever needs the true FOV — for calibration, or for
anything that projects between cameras — measure it properly with a grid target
and record the result here. Do not cite this section as the source.

### Known ISP caveat on the narrow pair

Recorded in the same build notes and repeated here because it affects image
data, not just identification: the two narrow cameras (`10-0044`, `10-0046`)
shipped with **no ISP boot data**, so the driver applies generic tuning rather
than the narrow-lens patch (lens id `FS`). They stream perfectly well at
1920x1536 and every timing metric is clean, but their lens-shading and
distortion correction is the wrong table for the lens in front of them. This is
invisible in a frame count and invisible in the manifest. Anyone doing
photometric or geometric work with the narrow pair needs to know it; anyone
doing detection or tracking probably does not.

---

## 6. Verification procedure — confirming physical position

This is the procedure that turns the UNVERIFIED position mapping into a verified
one. It takes about fifteen minutes and needs two people (or one person and a
patient parking brake).

### 6.1 Preconditions

* Vehicle stationary, ignition on, all six cameras powered.
* All six symlinks present: `ls -l /dev/cam_*` shows six entries.
* Engine **stopped**, so it does not hold the devices open:
  ```bash
  sudo systemctl stop blucap-engine
  ```
  A V4L2 node can only be opened by one process at a time. If capture fails with
  `Device or resource busy`, the engine is still running.

### 6.2 Capture a still from one camera

Headless-safe. Works over SSH with no display.

```bash
gst-launch-1.0 -e \
  v4l2src device=/dev/cam_front_wide num-buffers=15 ! \
  'video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1' ! \
  videoconvert ! jpegenc ! \
  multifilesink location=/tmp/check_front_wide_%02d.jpg
```

Then look at the **last** file written (`check_front_wide_14.jpg`), not the
first — auto-exposure needs roughly ten frames to settle and early frames are
often washed out or dark.

**The caps are not optional.** `width=1920,height=1536,framerate=30/1` must be
pinned exactly. Without them GStreamer negotiates something the sensor does not
advertise and the pipeline fails `not-negotiated` at start-up. Note the
asymmetry that makes this confusing: raw V4L2 *silently clamps* an out-of-range
request (ask `v4l2-ctl` for 2048 wide and you get 1920 back with no error, so
the capture appears to work at the wrong size), whereas GStreamer refuses
outright. **The width is 1920. It is never 2048.**

#### Expected benign warning

This appears on every capture on this platform and is **not** a fault:

```
WARNING: from element /GstPipeline:pipeline0/GstV4l2Src:v4l2src0: Signal lost
Additional debug info:
../sys/v4l2/gstv4l2src.c(693): gst_v4l2src_query_preferred_size ():
No input source was detected - video frames invalid
```

`gstv4l2src` queries an input-source concept the tegra driver does not
implement, and reports the empty answer as "signal lost". Verified 2026-07-31:
frames captured alongside this warning were valid, correctly exposed 1920x1536
images. **Do not chase it.** A genuinely dead camera fails differently — no
frames at all, or the pipeline never leaves PREROLL.

### 6.3 Live preview instead (only with a display attached)

```bash
gst-launch-1.0 \
  v4l2src device=/dev/cam_front_wide io-mode=2 ! \
  'video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1' ! \
  nvvidconv ! 'video/x-raw(memory:NVMM),format=NV12' ! \
  nv3dsink sync=false
```

`nv3dsink`, `nveglglessink`, `xvimagesink` and `autovideosink` are all present
on this image. `nvvidconv` is required between `v4l2src` and an NV sink to get
the buffers into NVMM memory. Add `fpsdisplaysink` in place of `nv3dsink` to
confirm the rate is genuinely 30 fps.

### 6.4 The one-camera-at-a-time procedure

The point is to make the answer unambiguous by ensuring **only one camera can
possibly see the target**.

1. **Occlude all six lenses.** Lens caps, gaffer tape, or a helper's hand. Do
   not skip this — an office or depot looks similar enough from several angles
   that a partially-occluded test gives a confident wrong answer.

2. **Pick a target that cannot be mistaken.** A high-contrast object held close:
   a sheet of paper with a large hand-written `FRONT`, a hi-vis vest, or a phone
   torch in a dim garage. It must be obvious in a 384-pixel-wide thumbnail.

3. **Uncover exactly one lens** — say the one you believe is front-facing — and
   hold the target in front of it.

4. **Capture from all six symlinks in turn** and note which one sees the target:

   ```bash
   for cam in front_wide front_narrow left right rear_wide rear_narrow; do
     gst-launch-1.0 -e \
       v4l2src device="/dev/cam_$cam" num-buffers=15 ! \
       'video/x-raw,format=UYVY,width=1920,height=1536,framerate=30/1' ! \
       videoconvert ! videoscale ! 'video/x-raw,width=480,height=384' ! \
       jpegenc ! multifilesink location="/tmp/verify_${cam}_%02d.jpg" \
       >/dev/null 2>&1
     # keep only the settled frame
     mv "/tmp/verify_${cam}_14.jpg" "/tmp/verify_${cam}.jpg" 2>/dev/null
     rm -f /tmp/verify_${cam}_*.jpg
     echo "captured $cam"
   done
   ```

   The five occluded cameras give near-black frames; the uncovered one shows the
   target. Exactly one should be bright. **If two are bright, an occlusion has
   slipped — redo it.**

5. **Record the result** in a table like this:

   | Physical position | Symlink that saw the target | `ATTR{name}` behind it |
   |---|---|---|
   | front (wide) | | |
   | front (narrow) | | |
   | left | | |
   | right | | |
   | rear (wide) | | |
   | rear (narrow) | | |

   Fill the third column with:
   ```bash
   udevadm info -a -n /dev/cam_front_wide | grep -m1 'ATTR{name}'
   ```

6. **Repeat for all six positions.** Do not infer the last one — verify it. The
   whole value of this procedure is that it makes no assumptions, and the sixth
   camera is exactly where an assumption would hide a swap.

### 6.5 Apply the verified mapping

1. Edit `/etc/udev/rules.d/99-blucap-cameras.rules` so each `ATTR{name}` gets
   the `SYMLINK+=` name matching the position you observed.
2. Edit `/etc/blucap/config.yaml` so each camera's `device:`, `position:` and
   `role:` agree with the table. The `id:` values appear in filenames and in the
   manifest, so keep them meaningful.
3. **Replace the UNVERIFIED banner** at the top of the rules file with the date,
   the name of the person who verified it, and the vehicle identifier. The next
   maintainer must be able to tell verified from assumed.
4. Reload and restart:
   ```bash
   sudo udevadm control --reload-rules
   sudo udevadm trigger --subsystem-match=video4linux --action=change
   sudo udevadm settle
   ls -l /dev/cam_*
   sudo -u blucap /usr/local/bin/blucap doctor
   sudo systemctl start blucap-engine
   ```
5. Record a proving session and confirm all six cameras and the expected
   geometry:
   ```bash
   blucap record --seconds 60
   blucap sessions
   ```

### 6.6 Confirming the recorded files

`ffprobe` is **not** installed on this image. Use `gst-discoverer-1.0`
(`/usr/bin/gst-discoverer-1.0`), which is:

```bash
gst-discoverer-1.0 /data/sessions/<session_id>/front_wide/front_wide_00000.mp4
```

Check that it reports `1920x1536`, 30 fps and H.265. Anything else means the
caps were not pinned somewhere in the chain.

---

## 7. When to re-verify

The mapping is not verified once and forever. Re-run §6 after any of:

* a camera or harness is replaced, moved, or re-seated;
* a deserializer board is swapped;
* the I2C addressing is changed (the `ATTR{name}` values change, and the udev
  rules stop matching — symlinks silently disappear);
* a JetPack or `isx031_camera` driver upgrade;
* any session where the operator reports the preview "looks wrong".

The `baseline:` block in `config.yaml` catches the software half of this
automatically: with `enforce: true` the engine refuses to start a session on a
software stack that differs from the captured known-good one. It cannot catch
the hardware half. Only §6 can.

---

## 8. Quick reference

```bash
# All six identities at a glance
for d in /dev/video[0-5]; do printf '%-14s ' "$d"; \
  udevadm info -a -n "$d" | grep -m1 'ATTR{name}'; done

# Current symlink targets
ls -l /dev/cam_*

# Is the driver loaded?
lsmod | grep isx031          # module is isx031_camera

# What formats does a node advertise?
v4l2-ctl -d /dev/cam_front_wide --list-formats-ext

# Reload rules after editing
sudo udevadm control --reload-rules && \
  sudo udevadm trigger --subsystem-match=video4linux --action=change

# Check a rules file parses (systemd >= 254)
udevadm verify /etc/udev/rules.d/99-blucap-cameras.rules
```
