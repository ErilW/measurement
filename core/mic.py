"""Maximum Inscribed Circle (MIC) measurement.

MIC is the largest circle that fits entirely inside a hole's silhouette:
the functional size of the hole (the largest pin that would pass through
it). It is computed from the full segmented silhouette, not from edge
points: a Euclidean distance transform of the hole mask peaks at the
MIC centre, and the peak value is the MIC radius.

This mirrors the stage-4 MIC used in the full-grid experiment
(distance transform of the silhouette, Chebyshev/L2 centre), packaged
for the desktop app.
"""

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

try:
    from core.scale_utils import scaled_kernel, scaled_min_area
except ImportError:  # dipakai sebagai modul top-level di luar paket
    from scale_utils import scaled_kernel, scaled_min_area  # type: ignore


def maximum_inscribed_circle(
    mask: np.ndarray,
) -> Optional[Tuple[float, float, float]]:
    """Compute the MIC of a binary silhouette.

    Args:
        mask: ``uint8`` image, non-zero pixels are the hole interior.

    Returns:
        ``(cx, cy, radius_px)`` with sub-pixel parabolic refinement of
        the distance-transform peak, or ``None`` for an empty mask.
    """
    if mask is None or mask.size == 0 or not np.any(mask):
        return None
    binary = (mask > 0).astype(np.uint8)
    # DIST_MASK_PRECISE (exact Euclidean) is required: the default 5x5
    # chamfer approximation underestimates distances by ~1.3%, which at
    # hole scale is a systematic MIC shrink of ~0.1 mm. Verified on
    # synthetic disks: precise bias <= 0.03 px for R = 20..80 px.
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val <= 0:
        return None
    cx, cy = float(max_loc[0]), float(max_loc[1])
    radius = float(max_val)

    # Parabolic refinement of the peak along both axes.
    h, w = dist.shape
    ix, iy = int(max_loc[0]), int(max_loc[1])

    def _peak_offset(fm: float, f0: float, fp: float) -> Tuple[float, float]:
        denom = fm - 2.0 * f0 + fp
        if denom >= 0:  # not a peak (flat or convex): keep the sample
            return 0.0, f0
        offset = 0.5 * (fm - fp) / denom
        offset = float(np.clip(offset, -1.0, 1.0))
        peak = f0 - 0.25 * (fm - fp) * offset
        return offset, float(peak)

    dx = dy = 0.0
    peak_x = peak_y = radius
    if 0 < ix < w - 1:
        dx, peak_x = _peak_offset(
            float(dist[iy, ix - 1]), radius, float(dist[iy, ix + 1])
        )
    if 0 < iy < h - 1:
        dy, peak_y = _peak_offset(
            float(dist[iy - 1, ix]), radius, float(dist[iy + 1, ix])
        )
    radius = 0.5 * (peak_x + peak_y)
    return cx + dx, cy + dy, radius


def segment_hole_mask(
    gray_roi: np.ndarray,
    factor: float = 1.0,
) -> Optional[np.ndarray]:
    """Segment the hole silhouette inside one ROI.

    Backlight setup: the plate is dark, holes are bright. Otsu splits
    the two; the component nearest the ROI centre is the target hole
    (neighbouring holes may intrude at the ROI corners).

    Args:
        gray_roi: Grayscale ROI around one hole.
        factor: Upscale factor of this ROI vs the native image
            (1.0 for RAW, 4.0 for an x4 SR crop). Blur / close kernel
            and the minimum area are scaled by it, so the pipeline
            behaves the same in physical units at any scale
            (FASE 5 finding, 30 Nov 2026: an un-scaled 5 px close
            kernel shifted MIC diameters by -0.12..-0.29 mm).

    Returns:
        Filled ``uint8`` mask of the target hole, or ``None``.
    """
    k = scaled_kernel(5, factor)
    blur = cv2.GaussianBlur(gray_roi, (k, k), 0)
    _, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    h, w = binary.shape
    # If the ROI centre landed on background (dark), invert: the hole
    # is the region containing the centre, whichever side Otsu put it.
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None
    roi_area = float(h * w)
    min_area = scaled_min_area(30, factor)
    centre = np.array([w / 2.0, h / 2.0])
    best_label, best_dist = None, None
    for label in range(1, n):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        # A component covering most of the ROI (or touching its border)
        # is background / the whole frame, not a hole. Without this
        # check a uniform image yields a bogus giant "hole".
        if area > 0.60 * roi_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        ww = int(stats[label, cv2.CC_STAT_WIDTH])
        hh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if x <= 0 or y <= 0 or x + ww >= w or y + hh >= h:
            continue
        d = float(np.hypot(*(centroids[label] - centre)))
        if best_dist is None or d < best_dist:
            best_label, best_dist = label, d
    if best_label is None:
        return None
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def measure_hole_mic(
    image: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
    factor: float = 1.0,
) -> Dict[str, float]:
    """Measure one hole's MIC diameter.

    Args:
        image: Full frame (BGR or grayscale).
        roi: ``(x, y, w, h)`` window around the hole, or ``None`` for
            the whole frame.
        factor: Upscale factor of ``image`` vs the native image
            (1.0 for RAW, 4.0 for an x4 SR crop); scales the blur /
            close kernel and minimum area (see ``segment_hole_mask``).

    Returns:
        Dict with ``center_x``, ``center_y`` (full-frame px),
        ``radius_px`` and ``diameter_px``; or ``{"error": ...}``.
    """
    if roi is not None:
        rx, ry, rw, rh = (int(v) for v in roi)
        if rw <= 0 or rh <= 0:
            return {"error": "Invalid ROI dimensions."}
        crop = image[ry:ry + rh, rx:rx + rw]
    else:
        rx, ry = 0, 0
        crop = image
    if crop.size == 0:
        return {"error": "Empty ROI."}
    gray = (
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    )
    mask = segment_hole_mask(gray, factor=factor)
    if mask is None:
        return {"error": "Hole silhouette not found in ROI."}
    result = maximum_inscribed_circle(mask)
    if result is None:
        return {"error": "MIC computation failed (empty silhouette)."}
    cx, cy, radius = result
    return {
        "center_x": float(rx + cx),
        "center_y": float(ry + cy),
        "radius_px": float(radius),
        "diameter_px": float(2.0 * radius),
    }
