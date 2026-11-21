"""Shared plate silhouette and backlit-hole blob detection.

This is the single implementation used by Register Plate and Live Inspection.
Coordinates returned by this module are always in the input frame's pixel domain.
"""
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np


def _plate_from_binary(dark_binary: np.ndarray, total_area: float,
                        relaxed: bool = False):
    """Pick the plate contour out of a dark-object binary image.

    Uses RETR_CCOMP and only top-level components: on phone photos the
    frame is mostly black surround, so the plate is a dark island inside
    the bright backlight panel and never appears as an external contour
    of the whole frame, while the panel boundary itself is a hole of
    the surround component and must not be mistaken for the plate.
    """
    contours, hierarchy = cv2.findContours(
        dark_binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours or hierarchy is None:
        return None
    parents = hierarchy[0][:, 3]
    lo_area = 0.01 * total_area if relaxed else 0.02 * total_area
    hi_area = 0.97 * total_area if relaxed else 0.75 * total_area
    lo_aspect, hi_aspect = (0.35, 2.80) if relaxed else (0.60, 1.60)
    candidates = []
    for contour, parent in zip(contours, parents):
        if parent != -1:
            continue
        area = cv2.contourArea(contour)
        if area < lo_area or area > hi_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bh <= 0:
            continue
        aspect = float(bw) / float(bh)
        if lo_aspect <= aspect <= hi_aspect:
            candidates.append((abs(aspect - 1.0), area, contour, (x, y, bw, bh)))
    if not candidates:
        return None
    if relaxed:
        # A phone photo can carry other squarish dark objects (rails,
        # shadows); the plate is the largest plausible one.
        candidates.sort(key=lambda item: -item[1])
    else:
        candidates.sort(key=lambda item: item[0])
    return candidates[0][2], candidates[0][3]


def find_plate_roi(gray: np.ndarray):
    """Return eroded plate-interior mask, outer contour and bounding box.

    First pass is the original fixed-threshold behaviour used on the
    backlight rig. When that isolates nothing (e.g. a phone photo with a
    warm translucent background), a second pass retries with an Otsu
    threshold and relaxed shape bounds before giving up.
    """
    h, w = gray.shape[:2]
    total_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)

    found = None
    _, dark_binary = cv2.threshold(blur, 90, 255, cv2.THRESH_BINARY_INV)
    found = _plate_from_binary(dark_binary, total_area, relaxed=False)
    if found is None:
        _, otsu_binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        found = _plate_from_binary(otsu_binary, total_area, relaxed=True)
    if found is None:
        return None, None, None

    plate_contour, bbox = found
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [plate_contour], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner_mask = cv2.erode(mask, kernel, iterations=2)
    return inner_mask, plate_contour, bbox


def detect_holes_full_frame(image: np.ndarray, min_area: float = 30.0,
                            max_area: float = 2000000.0) -> list:
    """Detect bright hole blobs over the whole frame (no plate mask).

    Fallback for frames where the plate silhouette cannot be isolated
    but the backlit holes are still visible as bright disks on a darker
    surround. Same multi-threshold contour logic as the plate-masked
    detector, deduped by centre distance.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contour_pool = []
    for threshold in (int(otsu_val), 128, 150, 180):
        _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (min_area <= area <= max_area):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.55:
                continue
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
    return holes


def detect_plate_and_holes(
    image: np.ndarray, min_area: float = 30.0, max_area: float = 2000000.0
) -> Dict[str, Any]:
    """Run the exact Register Plate silhouette + multi-threshold contour pipeline."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    plate_mask, plate_contour, bbox = find_plate_roi(gray)
    if plate_mask is None:
        # Plate outline not isolable: still try to find the holes over
        # the full frame so cropping/measurement can proceed. Callers
        # that need the plate orientation must check plate_contour.
        fallback_holes = detect_holes_full_frame(image, min_area, max_area)
        if fallback_holes:
            return {"plate_mask": None, "plate_contour": None,
                    "plate_bbox": None, "holes": fallback_holes,
                    "error": None, "fallback": "full_frame"}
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


# ----------------------------------------------------------------------
# Orientation-safe registered ID assignment (added for the 3-stage UI)
#
# The plain map_reference_holes_to_live() above orders both plate quads
# starting at the image's top-left corner. If the plate is placed
# rotated (90/180/270 deg), that start corner is a different physical
# corner and the projection lands rotated: for symmetric hole layouts
# IDs can be silently swapped. The helpers below remove that failure
# mode: they try every cyclic rotation of the live quad (or, when the
# registration has no plate polygon, match the hole-centre pattern
# itself) and report ambiguity instead of guessing.
# ----------------------------------------------------------------------


def _expected_sizes(registration: dict, live_holes: list) -> List[float]:
    """Expected hole sizes (px) from a registration.

    Registrations are inconsistent in the wild: some holes carry
    ``size``, others only ``radius``. Derive size = 2 * radius when
    ``size`` is absent instead of silently falling back to whatever
    live blob happens to be nearest.
    """
    sizes = []
    fallback = float(np.median([h["size"] for h in live_holes])) if live_holes else 40.0
    for hole in registration.get("holes", []):
        if hole.get("size"):
            sizes.append(float(hole["size"]))
        elif hole.get("radius"):
            sizes.append(2.0 * float(hole["radius"]))
        else:
            sizes.append(fallback)
    return sizes


def _global_match(
    projected: List[Tuple[float, float]],
    live_holes: list,
    expected_sizes: List[float],
) -> Dict[int, int]:
    """One-to-one matching, globally greedy by ascending distance.

    Unlike an in-order greedy pass, a hole processed late cannot have
    its blob stolen by an earlier hole with a worse distance.
    Returns {registration_index: live_index}.
    """
    pairs = []
    for i, (px, py) in enumerate(projected):
        gate = max(12.0, 0.65 * expected_sizes[i])
        for j, blob in enumerate(live_holes):
            d = float(np.hypot(blob["center"][0] - px, blob["center"][1] - py))
            if d <= gate:
                pairs.append((d, i, j))
    pairs.sort(key=lambda t: t[0])
    used_i, used_j, out = set(), set(), {}
    for _d, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        out[i] = j
        used_i.add(i)
        used_j.add(j)
    return out


def _match_score(
    matched: Dict[int, int],
    projected: List[Tuple[float, float]],
    live_holes: list,
) -> Tuple[int, float]:
    """(matched count, mean distance) — more matches wins, then lower distance."""
    if not matched:
        return 0, float("inf")
    dists = [
        float(np.hypot(
            live_holes[j]["center"][0] - projected[i][0],
            live_holes[j]["center"][1] - projected[i][1],
        ))
        for i, j in matched.items()
    ]
    return len(matched), float(np.mean(dists))


def map_reference_oriented(
    registration: dict,
    live_plate_contour: np.ndarray,
    live_holes: list,
) -> Optional[dict]:
    """Project registered centres trying all 4 live-quad rotations.

    Returns a dict with ``centers`` (projected, registration order),
    ``matched`` ({reg_idx: live_idx}), ``rotation_deg`` and
    ``ambiguous`` (True when another rotation scores nearly as well,
    meaning the layout cannot disambiguate orientation by itself).
    """
    reference_polygon = registration.get("plate_boundary_polygon") or []
    holes = registration.get("holes") or []
    if len(reference_polygon) < 4 or live_plate_contour is None or not holes:
        return None
    ref_contour = np.asarray(
        reference_polygon, dtype=np.float32
    ).reshape(-1, 1, 2)
    ref_quad = _ordered_plate_quad(ref_contour)
    live_quad = _ordered_plate_quad(live_plate_contour)
    centers = np.asarray(
        [h.get("center", [0, 0]) for h in holes], dtype=np.float32
    ).reshape(-1, 1, 2)
    expected = _expected_sizes(registration, live_holes)

    results = []
    for k in range(4):
        rolled = np.roll(live_quad, -k, axis=0)
        transform = cv2.getPerspectiveTransform(ref_quad, rolled)
        if not np.isfinite(transform).all():
            continue
        projected = cv2.perspectiveTransform(centers, transform).reshape(-1, 2)
        projected = [(float(x), float(y)) for x, y in projected]
        matched = _global_match(projected, live_holes, expected)
        count, mean_d = _match_score(matched, projected, live_holes)
        results.append({
            "rotation_deg": k * 90,
            "centers": projected,
            "matched": matched,
            "count": count,
            "mean_dist": mean_d,
        })
    if not results:
        return None
    results.sort(key=lambda r: (-r["count"], r["mean_dist"]))
    best = results[0]
    ambiguous = False
    if len(results) > 1:
        second = results[1]
        if (
            second["count"] == best["count"]
            and second["mean_dist"] <= best["mean_dist"] * 1.15 + 2.0
            and second["matched"] != best["matched"]
        ):
            ambiguous = True
    return {
        "centers": best["centers"],
        "matched": best["matched"],
        "rotation_deg": best["rotation_deg"],
        "ambiguous": ambiguous,
        "count": best["count"],
        "mean_dist": best["mean_dist"],
    }


def match_hole_pattern(
    ref_centers: List[Tuple[float, float]],
    live_centers: List[Tuple[float, float]],
    ratio_tol: float = 0.05,
) -> Optional[dict]:
    """Match two hole-centre patterns without any plate polygon.

    Finds the affine alignment reference -> live whose supporting
    triangle has matching side ratios (rotation/scale invariant),
    then verifies by inlier count over all points. Used for
    registrations that predate the plate_boundary_polygon field.

    Returns ``{"mapping": {ref_idx: live_idx}, "inliers": int,
    "ambiguous": bool}`` or ``None``.
    """
    ref = np.asarray(ref_centers, dtype=np.float64)
    live = np.asarray(live_centers, dtype=np.float64)
    if len(ref) < 3 or len(live) < 3:
        return None

    def _nn_scale(pts: np.ndarray) -> float:
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        return float(np.median(d.min(axis=1)))

    gate = max(10.0, 0.30 * _nn_scale(live))

    # Reference triangle: most spread-out triple (stable geometry).
    centroid = ref.mean(axis=0)
    i0 = int(np.argmax(np.linalg.norm(ref - centroid, axis=1)))
    i1 = int(np.argmax(np.linalg.norm(ref - ref[i0], axis=1)))
    line = ref[i1] - ref[i0]
    rel = ref - ref[i0]
    cross_z = line[0] * rel[:, 1] - line[1] * rel[:, 0]  # 2D cross (z-component)
    dists = np.abs(cross_z) / (np.linalg.norm(line) + 1e-9)
    i2 = int(np.argmax(dists))
    tri_ref_idx = [i0, i1, i2]
    tri_ref = ref[tri_ref_idx]
    ref_sides = sorted([
        float(np.linalg.norm(tri_ref[0] - tri_ref[1])),
        float(np.linalg.norm(tri_ref[1] - tri_ref[2])),
        float(np.linalg.norm(tri_ref[2] - tri_ref[0])),
    ])
    if ref_sides[0] <= 0:
        return None
    ref_ratios = np.array(ref_sides) / ref_sides[2]

    candidates = []
    n = len(live)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                tri = live[[a, b, c]]
                sides = sorted([
                    float(np.linalg.norm(tri[0] - tri[1])),
                    float(np.linalg.norm(tri[1] - tri[2])),
                    float(np.linalg.norm(tri[2] - tri[0])),
                ])
                if sides[0] <= 0:
                    continue
                ratios = np.array(sides) / sides[2]
                if np.max(np.abs(ratios - ref_ratios)) > ratio_tol:
                    continue
                candidates.append((a, b, c))
    if not candidates:
        return None

    import itertools

    scored = []
    for cand in candidates:
        live_tri = live[list(cand)]
        for perm in itertools.permutations(range(3)):
            src = tri_ref.astype(np.float32)
            dst = live_tri[list(perm)].astype(np.float32)
            affine = cv2.getAffineTransform(src, dst)
            proj = ref @ affine[:, :2].T + affine[:, 2]
            d = np.linalg.norm(live[None, :, :] - proj[:, None, :], axis=2)
            nearest = d.argmin(axis=1)
            dist = d[np.arange(len(ref)), nearest]
            inl = dist <= gate
            if inl.sum() < 3:
                continue
            rms = float(np.sqrt(np.mean(dist[inl] ** 2)))
            scored.append((int(inl.sum()), rms, affine, nearest, dist))
    if not scored:
        return None
    scored.sort(key=lambda t: (-t[0], t[1]))
    best = scored[0]
    ambiguous = False
    if len(scored) > 1:
        second = scored[1]
        if second[0] == best[0] and second[1] <= best[1] * 1.15 + 1.0:
            if not np.array_equal(second[3], best[3]):
                ambiguous = True
    _count, _rms, _affine, nearest, dist = best
    mapping = {
        i: int(nearest[i])
        for i in range(len(ref))
        if dist[i] <= gate
    }
    # Enforce one-to-one: keep the closest claim per live point.
    by_live: Dict[int, Tuple[float, int]] = {}
    for i, j in mapping.items():
        if j not in by_live or dist[i] < by_live[j][0]:
            by_live[j] = (float(dist[i]), i)
    mapping = {i: j for j, (_d, i) in by_live.items()}
    return {
        "mapping": mapping,
        "inliers": len(mapping),
        "ambiguous": ambiguous,
    }


def assign_registered_ids(registration: dict, detection: dict) -> dict:
    """Assign registration hole IDs to live detections, orientation-safe.

    Returns a dict:
        ``assignments``: list aligned with registration holes, each
            ``{hole_id, name, nominal_mm, live_index|None,
            projected_center|None}``
        ``mode``: ``"polygon"`` | ``"pattern"``
        ``rotation_deg``: detected plate rotation (polygon mode)
        ``ambiguous``: True when orientation/ID assignment is not
            uniquely determined — the caller must surface this, never
            silently trust the IDs.
        ``message``: human-readable summary.
    """
    reg_holes = registration.get("holes") or []
    live_holes = detection.get("holes") or []
    assignments = []
    polygon = registration.get("plate_boundary_polygon") or []

    def _blank(i: int, hole: dict) -> dict:
        return {
            "hole_id": hole.get("hole_id", f"H{i + 1:02d}"),
            "name": hole.get("name", hole.get("hole_id", f"H{i + 1:02d}")),
            "nominal_mm": hole.get("nominal_mm"),
            "live_index": None,
            "projected_center": None,
        }

    if len(polygon) >= 4 and detection.get("plate_contour") is not None:
        result = map_reference_oriented(
            registration, detection["plate_contour"], live_holes
        )
        if result is not None:
            for i, hole in enumerate(reg_holes):
                entry = _blank(i, hole)
                entry["projected_center"] = result["centers"][i]
                if i in result["matched"]:
                    entry["live_index"] = result["matched"][i]
                assignments.append(entry)
            return {
                "assignments": assignments,
                "mode": "polygon",
                "rotation_deg": result["rotation_deg"],
                "ambiguous": result["ambiguous"],
                "message": (
                    f"Mode polygon, rotasi plat {result['rotation_deg']} deg, "
                    f"{result['count']}/{len(reg_holes)} lubang terpasang."
                ),
            }

    # Fallback: match the centre pattern itself (no polygon stored).
    ref_centers = [tuple(h.get("center", (0, 0))) for h in reg_holes]
    live_centers = [tuple(b["center"]) for b in live_holes]
    pat = match_hole_pattern(ref_centers, live_centers) if len(reg_holes) >= 3 else None
    if pat is not None:
        for i, hole in enumerate(reg_holes):
            entry = _blank(i, hole)
            if i in pat["mapping"]:
                entry["live_index"] = pat["mapping"][i]
                entry["projected_center"] = live_centers[pat["mapping"][i]]
            assignments.append(entry)
        return {
            "assignments": assignments,
            "mode": "pattern",
            "rotation_deg": None,
            "ambiguous": pat["ambiguous"],
            "message": (
                f"Mode pola titik (registrasi tanpa polygon), "
                f"{pat['inliers']}/{len(reg_holes)} lubang terpasang."
            ),
        }

    for i, hole in enumerate(reg_holes):
        assignments.append(_blank(i, hole))
    return {
        "assignments": assignments,
        "mode": "none",
        "rotation_deg": None,
        "ambiguous": True,
        "message": "Pemasangan ID gagal: pola lubang tidak cocok dengan registrasi.",
    }


# ----------------------------------------------------------------------
# Canonical rectified registration (design: registration IS the truth)
#
# Registration stores the plate RECTIFIED: the plate quad is warped to
# a square-on canonical image, holes are registered in canonical
# coordinates with their nominals, and the reference image is that
# rectified image. At measurement time the live plate is warped into
# the same canonical frame, so orientation is aligned by construction;
# the only remaining question is the plate's physical rotation, which
# is recovered by matching the canonical centre pattern under the four
# frame rotations (cheap and reliable once perspective is removed).
# ----------------------------------------------------------------------


def rectify_plate(
    image: np.ndarray,
    plate_contour: np.ndarray,
    out_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int]]]:
    """Warp the plate quad to a square-on canonical image.

    Args:
        image: Full frame containing the plate.
        plate_contour: Outer plate contour (from detect_plate_and_holes).
        out_size: ``(W, H)`` of the canonical image. When ``None`` it is
            derived from the quad's edge lengths (approx. 1:1 px scale).

    Returns:
        ``(warped, M, (W, H))`` where ``M`` maps live px -> canonical
        px, or ``(None, None, None)`` on failure.
    """
    if plate_contour is None or image is None:
        return None, None, None
    quad = _ordered_plate_quad(plate_contour)  # TL, TR, BR, BL
    if out_size is None:
        top = float(np.linalg.norm(quad[1] - quad[0]))
        bottom = float(np.linalg.norm(quad[2] - quad[3]))
        left = float(np.linalg.norm(quad[3] - quad[0]))
        right = float(np.linalg.norm(quad[2] - quad[1]))
        W = int(round(max(top, bottom)))
        H = int(round(max(left, right)))
        W = min(max(W, 50), 4096)
        H = min(max(H, 50), 4096)
    else:
        W, H = int(out_size[0]), int(out_size[1])
    dst = np.array(
        [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32
    )
    M = cv2.getPerspectiveTransform(quad, dst)
    if not np.isfinite(M).all():
        return None, None, None
    warped = cv2.warpPerspective(image, M, (W, H), flags=cv2.INTER_LINEAR)
    return warped, M, (W, H)


def detect_holes_rectified(
    image: np.ndarray, min_area: float = 30.0, max_area: float = 2000000.0
) -> list:
    """Detect holes in a rectified plate image (plate fills the frame).

    Same multi-threshold contour logic as detect_plate_and_holes, but
    the plate mask is the whole frame: find_plate_roi would reject a
    plate that fills ~100% of the image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    threshold_value = max(90, int(np.median(gray) + 40))
    contour_pool = []
    for threshold in (threshold_value, 128, 150):
        _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (min_area <= area <= max_area):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            # Holes are round (circles or rounded slots); scratches and
            # surface speckles on the plate are not.
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < 0.50:
                continue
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
    return holes


def rotate_centers_canonical(
    centers: List[Tuple[float, float]], W: int, H: int, k: int
) -> List[Tuple[float, float]]:
    """Where canonical centres appear when the plate is rotated k*90 deg.

    Computed in normalised (u, v) coordinates so it is exact for any
    frame aspect: k=1 (90 CW): (u, v) -> (1 - v, u); k=2: (1 - u, 1 - v);
    k=3: (u, v) -> (v, 1 - u).
    """
    out = []
    for x, y in centers:
        u, v = x / W, y / H
        if k % 4 == 1:
            u, v = 1.0 - v, u
        elif k % 4 == 2:
            u, v = 1.0 - u, 1.0 - v
        elif k % 4 == 3:
            u, v = v, 1.0 - u
        out.append((u * W, v * H))
    return out


def assign_ids_canonical(
    registration: dict, aligned_holes: list, W: int, H: int
) -> dict:
    """Assign canonical registration IDs to holes in a rectified live image.

    Tries the four frame rotations of the canonical centre pattern and
    keeps the best global match. Same return shape as
    assign_registered_ids, with mode ``"canonical"``.
    """
    reg_holes = registration.get("holes") or []
    centers = [tuple(h.get("center", (0, 0))) for h in reg_holes]
    expected = _expected_sizes(registration, aligned_holes)
    results = []
    for k in range(4):
        proj = rotate_centers_canonical(centers, W, H, k)
        matched = _global_match(proj, aligned_holes, expected)
        count, mean_d = _match_score(matched, proj, aligned_holes)
        results.append({
            "rotation_deg": k * 90, "centers": proj, "matched": matched,
            "count": count, "mean_dist": mean_d,
        })
    results.sort(key=lambda r: (-r["count"], r["mean_dist"]))
    best = results[0]
    ambiguous = False
    if len(results) > 1:
        second = results[1]
        if (
            second["count"] == best["count"] and second["count"] > 0
            and second["mean_dist"] <= best["mean_dist"] * 1.15 + 2.0
            and second["matched"] != best["matched"]
        ):
            ambiguous = True
    assignments = []
    for i, hole in enumerate(reg_holes):
        entry = {
            "hole_id": hole.get("hole_id", f"H{i + 1:02d}"),
            "name": hole.get("name", hole.get("hole_id", f"H{i + 1:02d}")),
            "nominal_mm": hole.get("nominal_mm"),
            "live_index": None,
            "projected_center": best["centers"][i],
        }
        if i in best["matched"]:
            entry["live_index"] = best["matched"][i]
        assignments.append(entry)
    return {
        "assignments": assignments,
        "mode": "canonical",
        "rotation_deg": best["rotation_deg"],
        "ambiguous": ambiguous,
        "message": (
            f"Mode kanonik (rectified), rotasi plat {best['rotation_deg']} deg, "
            f"{best['count']}/{len(reg_holes)} lubang terpasang."
        ),
    }


def canonical_pattern_check(
    centers: List[Tuple[float, float]], sizes: List[float], W: int, H: int
) -> List[int]:
    """Rotations (deg) under which this centre pattern ALSO fully matches
    itself, i.e. rotations the pattern cannot distinguish. An empty list
    means the plate's orientation is uniquely recoverable from its hole
    pattern in the canonical frame.
    """
    fake = [{"center": [float(x), float(y)], "size": float(s)}
            for (x, y), s in zip(centers, sizes)]
    ambiguous = []
    for k in (1, 2, 3):
        proj = rotate_centers_canonical(centers, W, H, k)
        matched = _global_match(proj, fake, sizes)
        if len(matched) == len(centers):
            ambiguous.append(k * 90)
    return ambiguous


def canonical_size_for_quad(
    plate_contour: np.ndarray, H: np.ndarray
) -> Optional[Tuple[int, int]]:
    """Canonical frame size (W, H) for rectification, sized by calibration.

    The quad corners are mapped through the calibration homography
    ``H`` (image px -> mm on the measurement plane); the canonical
    size follows the plate's PHYSICAL extents in mm, at the local
    mm-per-px scale of ``H`` near the quad. Sizing from raw photo edge
    lengths instead would bake the perspective into the frame (the
    far edge is shorter in the photo), turning circles into ellipses
    of ~10% eccentricity. Returns ``None`` when H is unusable.
    """
    if plate_contour is None or H is None:
        return None
    H = np.asarray(H, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(H).all():
        return None
    quad = _ordered_plate_quad(plate_contour).astype(np.float64)  # TL TR BR BL
    pts_mm = cv2.perspectiveTransform(
        quad.reshape(-1, 1, 2).astype(np.float32), H.astype(np.float32)
    ).reshape(-1, 2).astype(np.float64)
    if not np.isfinite(pts_mm).all():
        return None
    width_mm = 0.5 * (
        np.linalg.norm(pts_mm[1] - pts_mm[0])
        + np.linalg.norm(pts_mm[2] - pts_mm[3])
    )
    height_mm = 0.5 * (
        np.linalg.norm(pts_mm[3] - pts_mm[0])
        + np.linalg.norm(pts_mm[2] - pts_mm[1])
    )
    if width_mm <= 0 or height_mm <= 0:
        return None
    # Local mm-per-px of H at the quad centre.
    centre = quad.mean(axis=0)
    probe = np.array(
        [[centre], [centre + (10.0, 0.0)], [centre + (0.0, 10.0)]],
        dtype=np.float32,
    )
    mm = cv2.perspectiveTransform(probe, H.astype(np.float32)).reshape(-1, 2)
    mpp = 0.5 * (
        float(np.linalg.norm(mm[1] - mm[0])) / 10.0
        + float(np.linalg.norm(mm[2] - mm[0])) / 10.0
    )
    if mpp <= 0:
        return None
    W = int(round(width_mm / mpp))
    Hh = int(round(height_mm / mpp))
    W = min(max(W, 50), 4096)
    Hh = min(max(Hh, 50), 4096)
    return W, Hh


def transfer_ids_to_live(
    registration: dict, canonical_result: dict, M: np.ndarray, live_holes: list
) -> Optional[dict]:
    """Transfer canonical-frame ID assignments onto live-frame blobs.

    The rectified frame is a SUPPORTING stage only: it decides the
    plate's orientation and which ID belongs to which physical hole.
    Measurement must run on the original live image (its aspect ratio
    untouched by any warp), so the canonical assignments are projected
    back through the inverse warp and matched one-to-one onto the
    holes detected in the live image.

    ``canonical_result`` is the dict returned by assign_ids_canonical;
    ``M`` is the live px -> canonical px warp from rectify_plate.
    Returns the same result shape with ``live_index`` referring to
    ``live_holes`` and ``projected_center`` in live coordinates.
    """
    proj = [e["projected_center"] for e in canonical_result["assignments"]]
    if not proj or M is None:
        return None
    M_inv = np.linalg.inv(np.asarray(M, dtype=np.float64))
    pts = np.asarray(proj, dtype=np.float64).reshape(-1, 1, 2)
    live_pts = cv2.perspectiveTransform(pts, M_inv).reshape(-1, 2)
    if not np.isfinite(live_pts).all():
        return None
    expected = _expected_sizes(registration, live_holes)
    matched = _global_match(
        [(float(x), float(y)) for x, y in live_pts], live_holes, expected
    )
    assignments = []
    for i, entry in enumerate(canonical_result["assignments"]):
        moved = dict(entry)
        moved["live_index"] = matched.get(i)
        moved["projected_center"] = (
            float(live_pts[i][0]), float(live_pts[i][1])
        )
        assignments.append(moved)
    return {
        "assignments": assignments,
        "mode": "canonical",
        "rotation_deg": canonical_result["rotation_deg"],
        "ambiguous": canonical_result["ambiguous"],
        "message": (
            canonical_result["message"]
            + f" ID dipindahkan ke citra asli: {len(matched)}/"
            f"{len(assignments)} terpasang untuk pengukuran."
        ),
    }
