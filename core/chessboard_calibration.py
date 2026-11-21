"""Chessboard-only calibration.

The app supports exactly one calibration target: a printed
chessboard. Three products, all from chessboard corners:

* simple scale (mm/px) from the corner spacing of one or more
  photos (pooled by median);
* intrinsic camera calibration (K, D) from multiple views;
* a planar homography H (image px -> board mm) from one view.

`pattern` is the number of INNER corners as (cols, rows). Corner
spacing equals the printed square size.
"""
from __future__ import annotations

import cv2
import numpy as np


def _detect_one(gray, pat):
    """One orientation: classic detector first, SB as fallback.

    Mirrors the mission-proven detector (run_chess.py, 2026-11-19):
    no FAST_CHECK (it rejects valid boards), and SB corners are NOT
    refined with cornerSubPix (on boards whose light squares carry
    print, subpix drags corners off the junctions).
    """
    ok, corners = cv2.findChessboardCorners(
        gray, pat, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if ok and corners is not None:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        refined = cv2.cornerSubPix(
            gray, corners.reshape(-1, 1, 2).astype(np.float32),
            (11, 11), (-1, -1), crit,
        )
        return refined.reshape(-1, 2).astype(np.float64)
    try:
        ok, corners = cv2.findChessboardCornersSB(
            gray, pat,
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY,
        )
    except cv2.error:
        ok, corners = False, None
    if ok and corners is not None and corners.reshape(-1, 2).shape[0] == pat[0] * pat[1]:
        return corners.reshape(-1, 2).astype(np.float64)
    return None


def find_chessboard(image, pattern):
    """Detect inner corners. Returns (corners (N,2) float64, pattern_used)
    or (None, pattern). Both orientations are tried; the winner is the
    one whose planar fit is geometrically consistent (RMSE <= 2 px),
    which rejects accidental partial matches.
    """
    if image is None:
        return None, tuple(pattern)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Detect on a downscaled copy: the SB detector on a 50 MP phone
    # photo blocks for minutes at full size. Corners are mapped back
    # to full-resolution coordinates afterwards.
    max_dim = 2000
    h, w = gray.shape[:2]
    factor = max_dim / float(max(h, w))
    if factor < 1.0:
        small = cv2.resize(
            gray, (round(w * factor), round(h * factor)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray
        factor = 1.0
    candidates = []
    for pat in (tuple(pattern), (pattern[1], pattern[0])):
        corners = _detect_one(small, pat)
        if corners is None:
            continue
        cols, rows = pat
        mm = np.array(
            [[c, r] for r in range(rows) for c in range(cols)], dtype=np.float64
        )
        H, _ = cv2.findHomography(mm, corners, method=0)
        if H is None:
            continue
        proj = cv2.perspectiveTransform(
            mm.reshape(-1, 1, 2), H
        ).reshape(-1, 2)
        rmse = float(np.sqrt(np.mean(np.linalg.norm(proj - corners, axis=1) ** 2)))
        candidates.append((rmse, corners, pat))
    if not candidates:
        return None, tuple(pattern)
    candidates.sort(key=lambda item: item[0])
    rmse, corners, pat = candidates[0]
    if rmse > 2.0:
        return None, tuple(pattern)
    return corners / factor, pat


def scale_from_corners(corners, pattern_used, square_mm):
    """Scale from grid-ordered corners: neighbour spacing in x and y."""
    cols, rows = pattern_used
    if corners is None or len(corners) != cols * rows:
        return None
    grid = corners.reshape(rows, cols, 2)
    dx = np.linalg.norm(np.diff(grid, axis=1), axis=2).ravel()
    dy = np.linalg.norm(np.diff(grid, axis=0), axis=2).ravel()
    spacings = np.concatenate([dx, dy])
    return {
        "scale_mm_per_px": float(square_mm / np.median(spacings)),
        "scale_x_mm_per_px": float(square_mm / np.median(dx)),
        "scale_y_mm_per_px": float(square_mm / np.median(dy)),
        "n_spacings": int(len(spacings)),
        "n_corners": int(cols * rows),
    }


def chessboard_scale(image, square_mm=35.0, pattern=(6, 4)):
    """Simple scale for one photo. Returns a result dict; on failure
    the dict carries an "error" key instead of raising.
    """
    corners, used = find_chessboard(image, pattern)
    if corners is None:
        return {"error": "pola chessboard tidak terdeteksi (pastikan seluruh papan masuk frame)"}
    res = scale_from_corners(corners, used, square_mm)
    if res is None:
        return {"error": "sudut chessboard tidak konsisten dengan pola"}
    res["pattern_used"] = list(used)
    return res


def calibrate_scale_multi(images, square_mm=35.0, pattern=(6, 4)):
    """Pooled simple scale: median of the per-photo scales."""
    per_image = []
    scales = []
    for image in images:
        res = chessboard_scale(image, square_mm, pattern)
        per_image.append(res)
        if "scale_mm_per_px" in res:
            scales.append(res["scale_mm_per_px"])
    pooled = float(np.median(scales)) if scales else None
    return {"scale_mm_per_px": pooled, "n_ok": len(scales), "per_image": per_image}


def _object_points(pattern, square_mm):
    cols, rows = pattern
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)
    return objp


def calibrate_intrinsics(views, square_mm=35.0, pattern=(6, 4)):
    """cv2.calibrateCamera over the views that show the full board.

    Returns dict with camera_matrix, dist_coeffs, rms, n_views_used,
    or an "error" entry.
    """
    objpoints, imgpoints, image_size = [], [], None
    for image in views:
        if image is None:
            continue
        h, w = image.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif (w, h) != image_size:
            continue
        corners, used = find_chessboard(image, pattern)
        if corners is None:
            continue
        objpoints.append(_object_points(used, square_mm))
        imgpoints.append(corners.astype(np.float32).reshape(-1, 1, 2))
    if len(objpoints) < 5:
        return {"error": f"perlu minimal 5 view dengan papan terdeteksi penuh, dapat {len(objpoints)}"}
    rms, K, D, _rvecs, _tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )
    return {
        "camera_matrix": K,
        "dist_coeffs": D.reshape(-1),
        "rms": float(rms),
        "n_views_used": len(objpoints),
        "image_size": image_size,
    }


def planar_homography(image, square_mm=35.0, pattern=(6, 4)):
    """H mapping image px -> board mm from one chessboard view."""
    corners, used = find_chessboard(image, pattern)
    if corners is None:
        return {"error": "pola chessboard tidak terdeteksi (pastikan seluruh papan masuk frame)"}
    obj = _object_points(used, square_mm)[:, :2].astype(np.float64)
    H, _mask = cv2.findHomography(corners, obj, method=0)
    if H is None:
        return {"error": "homography gagal dihitung"}
    scale = scale_from_corners(corners, used, square_mm)
    return {
        "H": H,
        "scale_mm_per_px": scale["scale_mm_per_px"] if scale else None,
        "n_corners": int(len(corners)),
        "pattern_used": list(used),
    }
