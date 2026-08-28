#!/bin/bash
# Reproducibly rebuild isx031_camera.ko (narrow-FS fix) entirely from on-system parts.
set -eu
KREL=$(uname -r)
SELF=$(cd "$(dirname "$0")" && pwd)
B=$(mktemp -d)
ER=${EXTRACT_REPO:?set EXTRACT_REPO to the directory holding the extracted e-con kernel sources}
cp "$ER/STURDeCAM31_CUOAGX/"*.c "$ER/STURDeCAM31_CUOAGX/"*.h "$B/"
cp "$SELF/isx031.c.PATCHED" "$B/isx031.c"          # the FS-forcing edit
mkdir -p "$B/prebuilt" "$B/include/nvidia"
cp "$ER/prebuilt/serialnumrw.o" "$ER/prebuilt/.serialnumrw.o.cmd" "$B/prebuilt/"
: > "$B/include/nvidia/conftest.h"
cat > "$B/Makefile" <<'MK'
ccflags-y += -Wno-unused-variable -Wno-unused-function
ccflags-y += -I$(src)/include -I/usr/src/nvidia/nvidia-public/include -I/usr/src/nvidia/nvidia-public/include/linux/platform/tegra
isx031_camera-objs := serdes.o isx031.o prebuilt/serialnumrw.o
obj-m := isx031_camera.o
MK
make -C /lib/modules/$KREL/build M="$B" \
  KBUILD_EXTRA_SYMBOLS="/usr/src/nvidia/nvidia-public/Module.symvers $SELF/econ_extra.symvers" modules
cp "$B/isx031_camera.ko" "$SELF/isx031_camera.FIXED.ko"
echo "built -> $SELF/isx031_camera.FIXED.ko"
