"""Perception: detection, drivable area, lane and depth over extracted frames.

Everything here is **image-space**. This rig has no camera calibration -- no
intrinsics, no extrinsics, no mounting angles have ever been measured -- so
nothing in this package can, or does, claim a metric ground position. Overlays
sit on the pixels they were computed from and are labelled as such.

Backends are probed at import time rather than assumed. On this machine the
useful path is TensorRT: ONNX Runtime ships CPU-only wheels for aarch64 and
PyTorch's published builds exclude ``sm_87``, so the GPU is reachable only
through TensorRT. Every prebuilt ``.engine`` found on disk was serialised by a
different TensorRT version and will not deserialise, so engines are always
rebuilt from ONNX and cached.
"""

from __future__ import annotations

__all__: list[str] = []
