"""Simple multi-photo scale calibration from ChArUco board photos.

The simple method: detect the ChArUco corners in one board photo, take
the pixel distances between neighbouring corners (neighbouring corners
sit exactly one square apart), and turn the median distance into a
millimetre-per-pixel scale. Several photos can be pooled: each photo
contributes its own scale and the profile stores the median across
photos, so one bad photo cannot drag the result.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np


def charuco_scale_mm_per_px(
    image: np.ndarray,
    square_size_mm: float = 35.0,
    marker_size_mm: float = 20.0,
    pattern_size: Tuple[int, int] = (5, 7),
    dict_type: int = cv2.aruco.DICT_6X6_250,
) -> Optional[dict]:
    """Scale of one board photo, or ``None`` when the board is not found.

    Returns ``{scale_mm_per_px, n_corners, n_pairs}``.
    """
    board = cv2.aruco.CharucoBoard(
        pattern_size, float(square_size_mm), float(marker_size_mm),
        cv2.aruco.getPredefinedDictionary(dict_type),
    )
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(image)
    if corners is None or ids is None or len(corners) < 8:
        return None
    flat = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    pts = {int(i): (float(x), float(y)) for i, (x, y) in zip(ids.flatten(), flat)}
    cols = int(pattern_size[0]) - 1  # charuco corners per row
    distances = []
    for cid, (x, y) in pts.items():
        for neighbour in (cid + 1, cid + cols):
            if neighbour not in pts:
                continue
            if neighbour == cid + 1 and cid % cols == cols - 1:
                continue  # row wrap: not a real neighbour
            nx, ny = pts[neighbour]
            distances.append(float(np.hypot(nx - x, ny - y)))
    if len(distances) < 4:
        return None
    median_px = float(np.median(distances))
    if median_px <= 0:
        return None
    return {
        "scale_mm_per_px": float(square_size_mm) / median_px,
        "n_corners": len(pts),
        "n_pairs": len(distances),
    }


def calibrate_simple(
    images: List[np.ndarray],
    square_size_mm: float = 35.0,
    marker_size_mm: float = 20.0,
    pattern_size: Tuple[int, int] = (5, 7),
) -> dict:
    """Pool the simple scale over several board photos.

    Returns ``{scale_mm_per_px, per_photo, n_ok}`` where ``per_photo``
    holds one entry per input image (``None`` when that photo's board
    was not detected). ``scale_mm_per_px`` is the median of the
    successful photos, or ``None`` when every photo failed.
    """
    per_photo = [
        charuco_scale_mm_per_px(img, square_size_mm, marker_size_mm, pattern_size)
        for img in images
    ]
    ok = [p["scale_mm_per_px"] for p in per_photo if p is not None]
    return {
        "scale_mm_per_px": float(np.median(ok)) if ok else None,
        "per_photo": per_photo,
        "n_ok": len(ok),
    }
