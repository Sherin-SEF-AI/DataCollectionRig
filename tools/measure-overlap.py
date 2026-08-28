#!/usr/bin/env python3
"""Measure actual field-of-view overlap between the 4 STURDeCAM31 cameras.

Runs ORB feature matching on every camera pair from a synchronized frame set
and reports how many geometrically-consistent (RANSAC-inlier) matches survive.
That number is the evidence for whether a stitch is even possible:

    < 20 inliers   -> effectively no overlap; nothing to stitch
    20-60          -> marginal; a stitch will be unstable
    > 60           -> genuine overlap

It also estimates the median pixel disparity of the inliers. Large, *variable*
disparity across the frame is the parallax signature: it means the cameras see
the same scene from meaningfully different viewpoints, and no homography can
align near and far objects simultaneously.

Usage:  measure-overlap.py [dir-with-cam0..3.png]
"""
import sys
import itertools
import numpy as np
import cv2

d = sys.argv[1] if len(sys.argv) > 1 else "."
imgs = {}
for i in range(4):
    im = cv2.imread(f"{d}/cam{i}.png", cv2.IMREAD_GRAYSCALE)
    if im is None:
        sys.exit(f"missing {d}/cam{i}.png")
    imgs[i] = cv2.resize(im, (960, 768))

orb = cv2.ORB_create(nfeatures=6000)
feat = {}
for i, im in imgs.items():
    kp, des = orb.detectAndCompute(im, None)
    feat[i] = (kp, des)
    print(f"  cam{i}: {len(kp)} keypoints")

bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
print(f"\n{'pair':<8} {'raw':>6} {'ratio':>7} {'inliers':>8} {'disparity px':>16}  verdict")

for a, b in itertools.combinations(range(4), 2):
    ka, da = feat[a]
    kb, db = feat[b]
    if da is None or db is None:
        continue
    # Lowe ratio test
    good = []
    for m, n in bf.knnMatch(da, db, k=2):
        if m.distance < 0.75 * n.distance:
            good.append(m)

    inl, disp = 0, float("nan")
    if len(good) >= 8:
        pa = np.float32([ka[m.queryIdx].pt for m in good])
        pb = np.float32([kb[m.trainIdx].pt for m in good])
        _, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
        if mask is not None:
            inl = int(mask.sum())
            sel = mask.ravel().astype(bool)
            if inl:
                disp = float(np.median(np.linalg.norm(pa[sel] - pb[sel], axis=1)))

    if inl < 20:
        v = "no overlap"
    elif inl < 60:
        v = "marginal"
    else:
        v = "REAL OVERLAP"
    print(f"cam{a}-cam{b} {len(good):>6} {'':>7} {inl:>8} {disp:>16.1f}  {v}")

print("\nHigh inlier counts with large scattered disparity = overlap WITH parallax:")
print("stitchable only for distant scenes, or by projecting onto a known surface.")
