#!/bin/bash
# Fix nvidia-l4t-jetson-io on L4T 39.2 (JetPack 7.2).
#
# nvidia-l4t-kernel-dtbs installs base DTBs directly into /boot, but
# jetson-io still searches /boot/dtb, which no package creates. Board()
# then raises "No DTB found for ...". Fall back to bootdir when the dtb
# subdirectory is absent.
#
# Idempotent: safe to run more than once.

set -euo pipefail

BOARD_PY=/opt/nvidia/jetson-io/Jetson/board.py
BACKUP="$BOARD_PY.pre-econ-backup"
MARKER="econ-setup: fall back to bootdir"

if [[ $EUID -ne 0 ]]; then
    echo "must run as root: sudo bash $0" >&2
    exit 1
fi

if grep -qF "$MARKER" "$BOARD_PY"; then
    echo "[=] board.py already patched, nothing to do"
else
    [[ -e "$BACKUP" ]] || { cp -a "$BOARD_PY" "$BACKUP"; echo "[+] backed up -> $BACKUP"; }

    python3 - "$BOARD_PY" "$MARKER" <<'PY'
import sys
path, marker = sys.argv[1], sys.argv[2]
src = open(path).read()

anchor = "        self.dtb = _board_get_dtb(self.compat, self.model, dtbdir)"
if anchor not in src:
    sys.exit("anchor line not found; refusing to patch")

patch = (
    f"        # {marker} when the 'dtb' subdir does not exist (L4T 39+\n"
    "        # ships base DTBs directly in /boot).\n"
    "        if not os.path.isdir(dtbdir):\n"
    "            dtbdir = os.path.dirname(dtbdir)\n"
    f"{anchor}"
)
open(path, "w").write(src.replace(anchor, patch, 1))
PY
    echo "[+] patched $BOARD_PY"
fi

python3 -m py_compile "$BOARD_PY" && echo "[+] syntax OK"

echo
echo "[*] context:"
grep -n -B2 -A1 "os.path.isdir(dtbdir)" "$BOARD_PY"

echo
echo "[*] dry run - hardware jetson-io can now see on the CSI connector:"
python3 /opt/nvidia/jetson-io/config-by-hardware.py -l
