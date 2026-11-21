"""Image loading for every format the app accepts.

Standard formats go through OpenCV. RAW camera files (DNG and
friends) cannot be read by OpenCV, so they are decoded with rawpy
(LibRaw): a full demosaic with the camera white balance, returned
as an 8-bit BGR array like any other loaded photo.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RAW_EXTS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".pef"}


def is_raw(path) -> bool:
    return Path(path).suffix.lower() in RAW_EXTS


def load_image(path) -> np.ndarray | None:
    """Load any supported image as BGR uint8, or None on failure."""
    p = Path(path)
    if p.suffix.lower() in RAW_EXTS:
        img = _load_raw(p)
        if img is not None:
            return img
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def _load_raw(p: Path) -> np.ndarray | None:
    try:
        import rawpy
    except ImportError:
        return None
    try:
        with rawpy.imread(str(p)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                output_bps=8,
                no_auto_bright=False,
            )
        if rgb is None:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None
