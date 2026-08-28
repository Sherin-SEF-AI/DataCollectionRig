# Downstream ISP Correction Toolkit

Recovers geometry / shading / color **in the capture pipeline** instead of the
camera's on-chip ISP. This is the independent fix for the narrow STURDeCAM31
cameras whose ISP boot data was never provisioned (they run generic tuning) —
but it applies to every camera and is standard AV practice (you calibrate each
camera anyway). See `../WORKING-SETUP.md` for the boot-data background.

Everything is `isp_correct.py <subcommand>`. Cameras are addressed by **stable
sensor id** (`bus-addr`, e.g. `9-0043`), never `/dev/videoN`.
`bus 9` = wide 128.7°, `bus 10` = narrow 54°.

## What each correction replaces

| Missing from boot data | Tool | Needs a target? | Status |
|---|---|---|---|
| color / white balance | `color-gray` | no | ✅ works on any scene |
| lens distortion (quick) | `undistort --hfov` | no | ✅ FOV-based, approximate |
| lens distortion (accurate) | `calibrate` + undistort | checkerboard | ready |
| lens shading / vignetting | `shade-calib` → `shade-apply` | flat white field | ✅ validated (16%→0.4%) |

## Quick wins (no target, run now)

```bash
# grab a frame by stable id
python3 isp_correct.py capture --cam 10-0044 --out narrow.png

# gray-world white balance
python3 isp_correct.py color-gray --in narrow.png --out narrow_wb.png

# straighten the wide fisheye (approximate, no calibration)
python3 isp_correct.py capture --cam 9-0043 --out wide.png
python3 isp_correct.py undistort --in wide.png --hfov 128.7 --out-hfov 90 --out wide_flat.png
```

## Lens-shading calibration (needs a flat white field)

Point the camera at an **evenly-lit white wall / lightbox / white screen** that
fills the frame, defocus slightly, then:

```bash
# capture a few flat-field frames (move slightly between shots)
for i in 1 2 3; do python3 isp_correct.py capture --cam 10-0044 --out flat_$i.png; done

python3 isp_correct.py shade-calib --flat 'flat_*.png' --out shade_10-0044.npz
python3 isp_correct.py shade-apply --in narrow.png --map shade_10-0044.npz --out narrow_flat.png
```

Build one map per camera (id in the filename). To display a white field on the
Jetson's own monitor: `feh --fullscreen <white.png>` (or any white image).

## Geometric calibration (accurate, needs a checkerboard)

Print/display a checkerboard, capture ~15–20 views at varied angles/positions,
then solve. Use `--model fisheye` for the wide (128.7°), `pinhole` for narrow (54°).
`--cols`/`--rows` are **inner** corners.

```bash
for i in $(seq 1 20); do
  read -p "position board, enter..."; python3 isp_correct.py capture --cam 9-0043 --out cb_$i.png
done
python3 isp_correct.py calibrate --images 'cb_*.png' --model fisheye \
        --cols 9 --rows 6 --square-mm 25 --out intr_9-0043.npz
```
Aim for RMS reprojection error < ~0.5 px. The saved `K`/`D` feed
`cv2.fisheye.initUndistortRectifyMap` (or `cv2.initUndistortRectifyMap` for
pinhole) to build an exact undistort map for your pipeline.

## Compose corrections

```bash
python3 isp_correct.py apply --in wide.png \
        --shade shade_9-0043.npz --undistort-hfov 128.7 --wb --out wide_corrected.png
```

## Honest limits

- You only receive **processed YUV**, not RAW — so demosaic quality and HDR
  tone-mapping done by the generic ISP **cannot** be improved downstream. This
  toolkit fixes geometry, shading, and color balance, which is what matters for
  training data; it is not a full substitute for correct in-camera tuning.
- The FOV-based `undistort` is approximate (assumes an equidistant fisheye from
  the datasheet HFOV). For metric accuracy use `calibrate`.
- Bake the per-camera maps into your capture/preprocessing once; don't recompute
  per frame.
