# Narrow-camera ISP tuning fix — self-built driver (no e-con)

**What it does:** rebuilds `isx031_camera.ko` with a one-line RAM-only edit that forces
the narrow (`FS`) lens profile for the 2 unprovisioned narrow modules (bus 10,
`10-0044` / `10-0046`). On boot the driver then loads `ISX031_STURDeCAM31_3.1.1.3.bin`
and flashes it to the camera NOR via its **own** routine — exactly how it provisioned
the 4 wide cameras. The 4 wides and any properly-provisioned camera are untouched
(the edit is gated on `blank serial && bootdata_flash_ver == 0`).

**The edit** (`isx031.c`, `cam_get_serial_number`, the `bootdata_flash_ver == 0` branch):
forge `serial_num` in RAM so chars 7-8 = `FS`; `serial_num_write()` is NOT called,
so nothing is written to the camera MCU serial. Non-persistent, reversible.

Built + verified entirely from on-system parts (no download): kernel headers,
`/usr/src/nvidia/nvidia-public` (headers + Module.symvers), e-con module source, and
the recovered `serialnumrw.o`. Module signing is not enforced (`SIG_FORCE` off), and
all imported symbol CRCs match the running `tegra-camera`/`mcu_pwm` -> it will load.

## Deploy (needs sudo; the reboot performs a ONE-TIME NOR flash — irreversible-ish)

```bash
# 1. Back up the current (stock e-con) driver so we can revert
sudo cp /lib/modules/$(uname -r)/updates/isx031_camera.ko ~/econ-setup/isx031-rebuild/isx031_camera.STOCK.ko.bak

# 2. Install the fixed driver
sudo cp ~/econ-setup/isx031-rebuild/isx031_camera.FIXED.ko /lib/modules/$(uname -r)/updates/isx031_camera.ko

# 3. Refresh module dependency data
sudo depmod -a

# 4. Reboot (NOT modprobe -r: cold boot re-enumerates cleanly). This boot flashes 3.1.1.3.
sudo reboot
```

## Verify after reboot

```bash
dmesg | grep -iE 'isx031 10-004[46].*(Lens identifier|Matched lens|Patch Update|NOR Flash CRC)'
```
Expect for BOTH narrow cams: `Lens identifier:  FS` -> `Matched lens ISX031_STURDeCAM31_3.1.1.3.bin`
-> `Patch Update Success` -> `NOR Flash CRC ... success`. Then compare narrow image quality.

## Recovery (if a narrow cam misbehaves or images look worse)

```bash
sudo cp ~/econ-setup/isx031-rebuild/isx031_camera.STOCK.ko.bak /lib/modules/$(uname -r)/updates/isx031_camera.ko
sudo depmod -a && sudo reboot
```
Restoring the stock module + reboot reverts the driver; the sensor falls back to the
CRC-healthy base boot data. The only non-reverting action is the 9 KB narrow-patch NOR
write itself (e-con's genuine bin, low brick risk, self-CRC-checked with I2C-boot fallback).

## Optional: validate on ONE camera first
Physically unplug one narrow FAKRA before the first boot, confirm the remaining narrow
cam provisions cleanly (`Lens identifier: FS`, good image), then reconnect the other and
reboot again.

## Rebuild from scratch
`./build.sh` reproduces `isx031_camera.FIXED.ko` from source.
