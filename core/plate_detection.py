"""Shared plate silhouette and backlit-hole blob detection.

This is the single implementation used by Register Plate and Live Inspection.
Coordinates returned by this module are always in the input frame's pixel domain.
"""
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np


def find_plate_roi(gray: np.ndarray):
    """Return eroded plate-interior mask, outer contour and bounding box."""
    h, w = gray.shape[:2]
    total_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, dark_binary = cv2.threshold(blur, 90, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(
        dark_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None, None, None

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.02 * total_area or area > 0.75 * total_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bh <= 0:
            continue
        aspect = float(bw) / float(bh)
        if 0.60 <= aspect <= 1.60:
            candidates.append((abs(aspect - 1.0), area, contour, (x, y, bw, bh)))
    if not candidates:
        return None, None, None

    candidates.sort(key=lambda item: item[0])
    plate_contour, bbox = candidates[0][2], candidates[0][3]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [plate_contour], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner_mask = cv2.erode(mask, kernel, iterations=2)
    return inner_mask, plate_contour, bbox


def detect_plate_and_holes(
    image: np.ndarray, min_area: float = 30.0, max_area: float = 2000000.0
) -> Dict[str, Any]:
    """Run the exact Register Plate silhouette + multi-threshold contour pipeline."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    plate_mask, plate_contour, bbox = find_plate_roi(gray)
    if plate_mask is None:
        return {"plate_mask": None, "plate_contour": None, "plate_bbox": None,
                "holes": [], "error": "Could not isolate the dark plate silhouette."}

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    plate_pixels = gray[plate_mask > 0]
    threshold_value = max(90, int(np.median(plate_pixels) + 40)) if len(plate_pixels) else 110
    contour_pool = []
    for threshold in (threshold_value, 128, 150):
        _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        inside = cv2.bitwise_and(binary, binary, mask=plate_mask)
        contours, _ = cv2.findContours(
            inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                contour_pool.append(contour)

    unique = []
    for contour in contour_pool:
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if not any(np.hypot(cx - item[0], cy - item[1]) < 8.0 for item in unique):
            unique.append((cx, cy, radius, contour))

    holes = []
    for cx, cy, radius, contour in unique:
        holes.append({
            "center": [float(cx), float(cy)],
            "size": float(radius * 2.0),
            "radius": float(radius),
            "area": float(cv2.contourArea(contour)),
            "contour": contour,
        })
    holes.sort(key=lambda item: (round(item["center"][1] / 60.0), item["center"][0]))
    return {"plate_mask": plate_mask, "plate_contour": plate_contour,
            "plate_bbox": bbox, "holes": holes, "error": None}


def _ordered_plate_quad(contour: np.ndarray) -> np.ndarray:
    """Get four consistently ordered plate corners for projective matching."""
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    points = approx.reshape(-1, 2).astype(np.float32) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(contour))
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    # Start at top-left; preserve cyclic order.
    start = int(np.argmin(points[:, 0] + points[:, 1]))
    points = np.roll(points, -start, axis=0)
    # Ensure TL -> TR -> BR -> BL orientation.
    if points[1, 0] < points[-1, 0]:
        points = points[[0, 3, 2, 1]]
    return points.astype(np.float32)


def map_reference_holes_to_live(
    registration: dict, live_plate_contour: np.ndarray
) -> Optional[List[Tuple[float, float]]]:
    """Project registered hole centers into live frame using plate quadrilaterals."""
    reference_polygon = registration.get("plate_boundary_polygon") or []
    holes = registration.get("holes") or []
    if len(reference_polygon) < 4 or live_plate_contour is None:
        return None
    ref_contour = np.asarray(reference_polygon, dtype=np.float32).reshape(-1, 1, 2)
    ref_quad = _ordered_plate_quad(ref_contour)
    live_quad = _ordered_plate_quad(live_plate_contour)
    transform = cv2.getPerspectiveTransform(ref_quad, live_quad)
    if not np.isfinite(transform).all():
        return None
    centers = np.asarray([h.get("center", [0, 0]) for h in holes],
                         dtype=np.float32).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(centers, transform).reshape(-1, 2)
    return [(float(x), float(y)) for x, y in projected]
