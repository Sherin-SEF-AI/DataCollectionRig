# Setup

Install and repair scripts for the rig. Read
[../docs/working-setup.md](../docs/working-setup.md) for the full recipe and
[../docs/troubleshooting.md](../docs/troubleshooting.md) for what each repair
script is for.

Every script here is idempotent and safe to re-run.

---

## `camera-driver/`

The e-con STURDeCAM31 driver package is **not redistributed in this repository**
— obtain it from e-con for your product and L4T version. These scripts fix the
two install-time bugs in the vendor installer and repair the two things an L4T
package update breaks.

| Script | Purpose | Reboot |
|---|---|---|
| `fix-jetson-io.sh` | Patch `jetson-io`'s `board.py`. The vendor installer calls `config-by-hardware.py`, which fails with `No DTB found` because it looks in `/boot/dtb` while L4T 39 puts base DTBs directly in `/boot`. **Reverts on any `nvidia-l4t-jetson-io` update.** | no |
| `finish-install.sh` | Completes the two steps the vendor installer aborts before (it runs `source ~/.bashrc` under `set -u`): installs `e-multicam.elf`, writes `/etc/modules`. | no |
| `fix_camera_dtb.sh` | Merge the camera overlay into a **separately named** DTB so a future L4T update cannot silently clobber it, and point extlinux at it. | **yes** |
| `fix_econ_modules.sh` | Reinstall e-con's patched `tegra-camera.ko` / `capture-ivc.ko` / `isx031_camera.ko` / `mcu_pwm.ko` after an L4T update replaced them with stock builds, then verify the exported symbols. | **yes** |

`/etc/modules` deliberately omits e-con's `bluedroid_pm` and `nvhost_vi` —
neither exists on Orin, and listing them fails
`systemd-modules-load.service`.

---

## `udev/`

`99-blucap-cameras.rules` creates stable `/dev/cam_*` symlinks keyed on
`ATTR{name}`, which encodes the sensor's I²C address and is stable across
reboots and deserializer link re-trains. **`/dev/videoN` numbering is not
stable** — plugging in any other V4L2 device renumbers the cameras.

```bash
sudo cp udev/99-blucap-cameras.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux --action=change
ls -l /dev/cam_*
```

> The `position:` half of these names (`front`, `left`, `right`, `rear`) is
> assigned **by convention**, in ascending I²C address order. It has not been
> verified against the vehicle. See
> [../docs/camera-device-mapping.md](../docs/camera-device-mapping.md) §6 before
> collecting anything you intend to keep.

---

## `boot-sync/`

An ordering fix for boot-time frame sync. **It does not enable frame sync**, and
`install.sh` deliberately does not enable any service.

The problem it solves: the isx031 video nodes carry
`TAGS=:uaccess:seat:` and **no `systemd` tag**, so systemd never activates
`dev-videoN.device` units — they sit `loaded / inactive (dead)` forever. Any unit
ordering itself `After=dev-video0.device` therefore has *no ordering at all* and
is free to run before `/dev/video*` exist.

| File | Purpose |
|---|---|
| `99-isx031-systemd.rules` | Tag the six nodes `systemd` so the device units activate and `After=` becomes meaningful |
| `blucap-framesync-wait` | Readiness probe — the sensor subdev binds a moment *after* its node appears, and a control write in that window errors out |
| `dropin/10-wait-for-nodes.conf` | Wires the probe in as `ExecStartPre` via a drop-in, leaving the packaged unit untouched |
| `install.sh` | Installs the above; does **not** enable anything |

```bash
sudo bash boot-sync/install.sh
systemctl list-units --type=device | grep video    # expect 6, all active
```

Frame sync at boot is **not currently supported** — see
[../docs/frame-sync.md](../docs/frame-sync.md) §6 for the cold-boot failure and
the experiment that would clear it. Until then, warm-start with
`tools/enable_sync.sh`.

---

## `systemd/`

Service units. Read the header of each before enabling it — at least one is
deliberately shipped disabled and says so.
