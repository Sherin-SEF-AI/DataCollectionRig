!!! DO NOT INSTALL isx031_camera.FIXED.ko.DO-NOT-DEPLOY-CRASHES !!!
It was built against a STUB nvidia/conftest.h -> ABI-incompatible with the running
tegra-camera core. It enumerates cameras but CRASHES the kernel on streaming.

OUTCOME (2026-07-14): The narrow cameras are ALREADY FIXED and need nothing further.
The custom module's one-time NOR flash of 3.1.1.3 set bootdata version != 0; the
STOCK e-con driver then auto-generated + wrote serial "D1-eECCFS-DUMMY" (chars 7-8
= FS) to each narrow MCU. Now the genuine stock driver resolves them natively:
  Lens identifier: FS -> Matched ISX031_STURDeCAM31_3.1.1.3.bin -> BOOTDATA 3.1.1.3
Self-sustaining across reboots. Keep the stock driver installed. The .bak here is
the stock driver if you ever need to restore it again.
