"""Metrology Algorithms Module.

Provides modular algorithms for:
1. Binarization: Otsu, Adaptive Gaussian, Triangle, Fixed Threshold.
2. Subpixel Edge Extraction:
   - Sobel_Parabola (Primary: radial ray, 1D gradient, parabolic interpolation)
   - Zernike_Moments (Orthogonal polynomial projection M11)
   - Gradient_Interpolation (2D Sobel gradient second-order Taylor extremum)
   - Profile_Fitting (1D radial edge profile derivative parabolic fit)
   - Spatial_Moments (Tabatabai/Lyvers spatial moment centroid displacement)
   - Intensity_Interpolation (50% half-maximum intensity crossing)
   - Direct_Contour_LS (Baseline: raw integer contour without refinement)
3. Circle Fitting: Kåsa / Pratt algebraic least-squares circle fit.
"""

from typing import List, Dict, Optional, Tuple
import cv2
import numpy as np


BINARIZATION_METHODS: List[str] = [
    "Otsu",
    "Adaptive_Gaussian",
    "Triangle",
    "Fixed_Threshold",
]

SUBPIXEL_METHODS: List[str] = [
    "Sobel_Parabola",
    "Zernike_Moments",
    "Gradient_Interpolation",
    "Profile_Fitting",
    "Spatial_Moments",
    "Intensity_Interpolation",
    "Direct_Contour_LS",
]


def find_best_hole_contour(
    binary: np.ndarray,
    min_area: float = 20.0,
    expected_center: Optional[Tuple[float, float]] = None,
    expected_diameter: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Find the best circular hole contour inside a cropped patch.

    Filters candidates by area, circularity, and proximity to expected center.
    """
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None

    h, w = binary.shape[:2]
    if expected_center is None:
        target_cx, target_cy = w / 2.0, h / 2.0
    else:
        target_cx, target_cy = expected_center

    best_cnt = None
    best_score = float("inf")

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_area:
            continue
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity < 0.25:
            continue

        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
        else:
            (cx, cy), _ = cv2.minEnclosingCircle(c)

        dist = float(np.hypot(cx - target_cx, cy - target_cy))

        if expected_diameter is not None and expected_diameter > 0:
            # Registration size is a localization prior, not a measurement.
            # Reject background/neighbor contours that cannot belong to this hole.
            equivalent_diameter = 2.0 * np.sqrt(area / np.pi)
            ratio = equivalent_diameter / float(expected_diameter)
            max_center_error = max(3.0, float(expected_diameter) * 0.30)
            if dist > max_center_error or not (0.55 <= ratio <= 1.60):
                continue
            size_error = abs(np.log(max(ratio, 1e-8)))
            center_error = dist / max(float(expected_diameter) * 0.30, 1.0)
            score = center_error + size_error + (1.0 - circularity)
        else:
            score = dist / (circularity + 1e-4)

        if score < best_score:
            best_score = score
            best_cnt = c

    return best_cnt


def apply_binarization(gray: np.ndarray, method: str = "Otsu") -> np.ndarray:
    """Binarize a grayscale image using the chosen method.

    Assumes a backlit workpiece image where the hole interior is bright and
    background / plate material is dark. Returns a binary mask where holes are 255.
    """
    if method == "Otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "Adaptive_Gaussian":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 2
        )
    elif method == "Triangle":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    elif method == "Fixed_Threshold":
        # Midpoint of non-zero elements or fixed 110
        thresh_val = int(np.clip(np.median(gray) + 20, 60, 180))
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    else:
        # Fallback to Otsu
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def fit_circle_least_squares(pts: np.ndarray) -> Optional[Dict[str, float]]:
    """Fit a circle to 2D points using algebraic least squares (Kåsa / Pratt).

    Args:
        pts: (N, 2) array of coordinates (pixels or mm).

    Returns:
        Dict with 'cx', 'cy', 'radius', 'diameter' or None if degenerate.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return None

    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = -(x**2 + y**2)

    try:
        c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        xc = -0.5 * c[0]
        yc = -0.5 * c[1]
        val = xc**2 + yc**2 - c[2]
        if val <= 0:
            return None
        r = np.sqrt(val)
        return {
            "cx": float(xc),
            "cy": float(yc),
            "radius": float(r),
            "diameter": float(2.0 * r),
        }
    except Exception:
        return None


def extract_subpixel_points(
    gray: np.ndarray,
    contour: np.ndarray,
    method: str = "Sobel_Parabola",
    search_radius: int = 5,
    sample_count: int = 11,
) -> np.ndarray:
    """Extract refined subpixel coordinates along a hole contour.

    Args:
        gray: Grayscale input image (H, W), dtype uint8 or float32.
        contour: (N, 1, 2) or (N, 2) contour points.
        method: One of SUBPIXEL_METHODS.
        search_radius: Normal ray search radius in pixels.
        sample_count: Number of samples along normal ray.

    Returns:
        (M, 2) array of float32 subpixel coordinates.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)
    if n < 5:
        return pts.astype(np.float32)

    if method == "Direct_Contour_LS":
        # Baseline: raw contour points directly
        return pts.astype(np.float32)

    h, w = gray.shape[:2]
    centroid = np.mean(pts, axis=0)

    # ─────────────────────────────────────────────────────────────────
    # 1. Sobel_Parabola: 1D radial ray central difference + parabolic peak
    # ─────────────────────────────────────────────────────────────────
    if method == "Sobel_Parabola":
        offsets = np.linspace(-search_radius, search_radius, sample_count)
        sub_pts = []
        for i in range(n):
            ip = (i + 1) % n
            im = (i - 1) % n
            tangent = pts[ip] - pts[im]
            t_len = np.linalg.norm(tangent)
            if t_len < 1e-6:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / t_len
            if np.dot(normal, pts[i] - centroid) < 0:
                normal = -normal

            px, py = pts[i]
            sx = px + offsets * normal[0]
            sy = py + offsets * normal[1]
            if np.any(sx < 0) or np.any(sx >= w - 1) or np.any(sy < 0) or np.any(sy >= h - 1):
                continue

            # Bilinear interpolation
            profile = np.zeros(sample_count, dtype=np.float64)
            for j in range(sample_count):
                x0, y0 = int(sx[j]), int(sy[j])
                fx, fy = sx[j] - x0, sy[j] - y0
                val = (
                    gray[y0, x0] * (1 - fx) * (1 - fy)
                    + gray[y0, min(x0 + 1, w - 1)] * fx * (1 - fy)
                    + gray[min(y0 + 1, h - 1), x0] * (1 - fx) * fy
                    + gray[min(y0 + 1, h - 1), min(x0 + 1, w - 1)] * fx * fy
                )
                profile[j] = val

            gradient = np.zeros(sample_count, dtype=np.float64)
            gradient[1:-1] = np.abs(profile[2:] - profile[:-2]) / 2.0
            gradient[0] = np.abs(profile[1] - profile[0])
            gradient[-1] = np.abs(profile[-1] - profile[-2])

            valid_mask = np.abs(offsets) <= 2.0
            masked_grad = np.where(valid_mask, gradient, 0.0)
            pk = np.argmax(masked_grad)
            if masked_grad[pk] == 0:
                continue

            if 0 < pk < sample_count - 1:
                gp, gc, gn = gradient[pk - 1], gradient[pk], gradient[pk + 1]
                denom = 2.0 * (2.0 * gc - gp - gn)
                delta = (gn - gp) / denom if abs(denom) > 1e-10 else 0.0
            else:
                delta = 0.0

            t = (pk + delta) / float(sample_count - 1)
            edge_off = offsets[0] + t * (offsets[-1] - offsets[0])
            sub_pts.append([px + edge_off * normal[0], py + edge_off * normal[1]])

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────
    # 2. Zernike_Moments: Orthogonal complex moments M11
    # ─────────────────────────────────────────────────────────────────
    if method == "Zernike_Moments":
        sub_pts = []
        radius_w = 3
        for pt in pts:
            px, py = int(round(pt[0])), int(round(pt[1]))
            if py - radius_w < 0 or py + radius_w >= h or px - radius_w < 0 or px + radius_w >= w:
                sub_pts.append(pt)
                continue
            patch = gray[py - radius_w : py + radius_w + 1, px - radius_w : px + radius_w + 1].astype(np.float32)
            ph, pw = patch.shape
            y_idx, x_idx = np.indices((ph, pw))
            x_n = (x_idx - radius_w) / float(radius_w)
            y_n = (y_idx - radius_w) / float(radius_w)
            r_mat = np.sqrt(x_n**2 + y_n**2)
            mask = r_mat <= 1.0
            if np.sum(mask) == 0:
                sub_pts.append(pt)
                continue

            theta = np.arctan2(y_n, x_n)
            V_real = r_mat * np.cos(theta) * patch
            V_imag = r_mat * np.sin(theta) * patch
            M11 = np.sum(V_real[mask]) + 1j * np.sum(V_imag[mask])
            if abs(M11) > 1e-6:
                phi = np.angle(M11)
                patch_sum = np.sum(patch[mask]) + 1e-6
                dx = 0.5 * radius_w * np.cos(phi) / patch_sum
                dy = 0.5 * radius_w * np.sin(phi) / patch_sum
                sub_pts.append([pt[0] + np.clip(dx, -1.0, 1.0), pt[1] + np.clip(dy, -1.0, 1.0)])
            else:
                sub_pts.append(pt)

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────
    # 3. Gradient_Interpolation: 2D Sobel gradient second-order Taylor
    # ─────────────────────────────────────────────────────────────────
    if method == "Gradient_Interpolation":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        sub_pts = []
        for pt in pts:
            px, py = int(round(pt[0])), int(round(pt[1]))
            if py <= 1 or py >= h - 2 or px <= 1 or px >= w - 2:
                sub_pts.append(pt)
                continue
            g_c = mag[py, px]
            g_l, g_r = mag[py, px - 1], mag[py, px + 1]
            denom_x = g_l - 2 * g_c + g_r
            dx = 0.5 * (g_l - g_r) / denom_x if abs(denom_x) > 1e-5 else 0.0

            g_u, g_d = mag[py - 1, px], mag[py + 1, px]
            denom_y = g_u - 2 * g_c + g_d
            dy = 0.5 * (g_u - g_d) / denom_y if abs(denom_y) > 1e-5 else 0.0

            sub_pts.append([pt[0] + np.clip(dx, -0.6, 0.6), pt[1] + np.clip(dy, -0.6, 0.6)])

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────
    # 4. Profile_Fitting: 1D radial normal profile derivative peak
    # ─────────────────────────────────────────────────────────────────
    if method == "Profile_Fitting":
        sub_pts = []
        length = 5
        offsets = np.arange(-length, length + 1)
        for i in range(n):
            tangent = pts[(i + 1) % n] - pts[(i - 1) % n]
            t_len = np.linalg.norm(tangent)
            if t_len < 1e-6:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / t_len
            if np.dot(normal, pts[i] - centroid) < 0:
                normal = -normal

            px, py = pts[i]
            sx = px + offsets * normal[0]
            sy = py + offsets * normal[1]
            if np.any(sx < 0) or np.any(sx >= w - 1) or np.any(sy < 0) or np.any(sy >= h - 1):
                continue

            prof = [gray[int(round(y)), int(round(x))] for x, y in zip(sx, sy)]
            grad = np.gradient(prof)
            pk = np.argmax(np.abs(grad))
            if 0 < pk < len(grad) - 1:
                denom = grad[pk - 1] - 2 * grad[pk] + grad[pk + 1]
                off = 0.5 * (grad[pk - 1] - grad[pk + 1]) / denom if abs(denom) > 1e-5 else 0.0
            else:
                off = 0.0

            sub_pts.append([px + (offsets[pk] + off) * normal[0], py + (offsets[pk] + off) * normal[1]])

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────
    # 5. Spatial_Moments: Tabatabai / Lyvers local moment centroid
    # ─────────────────────────────────────────────────────────────────
    if method == "Spatial_Moments":
        sub_pts = []
        ws = 3
        for pt in pts:
            px, py = int(round(pt[0])), int(round(pt[1]))
            if py - ws < 0 or py + ws >= h or px - ws < 0 or px + ws >= w:
                sub_pts.append(pt)
                continue
            win = gray[py - ws : py + ws + 1, px - ws : px + ws + 1].astype(np.float32)
            y_i, x_i = np.indices(win.shape)
            m00 = np.sum(win)
            if m00 < 1e-5:
                sub_pts.append(pt)
                continue
            cx_l = np.sum(x_i * win) / m00
            cy_l = np.sum(y_i * win) / m00
            sub_pts.append([px + np.clip(cx_l - ws, -1.0, 1.0), py + np.clip(cy_l - ws, -1.0, 1.0)])

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # ─────────────────────────────────────────────────────────────────
    # 6. Intensity_Interpolation: 50% transition level crossing
    # ─────────────────────────────────────────────────────────────────
    if method == "Intensity_Interpolation":
        sub_pts = []
        length = 5
        offsets = np.arange(-length, length + 1)
        # Target intensity is median threshold
        target = float(np.median(gray))
        for i in range(n):
            tangent = pts[(i + 1) % n] - pts[(i - 1) % n]
            t_len = np.linalg.norm(tangent)
            if t_len < 1e-6:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / t_len
            if np.dot(normal, pts[i] - centroid) < 0:
                normal = -normal

            px, py = pts[i]
            sx = px + offsets * normal[0]
            sy = py + offsets * normal[1]
            if np.any(sx < 0) or np.any(sx >= w - 1) or np.any(sy < 0) or np.any(sy >= h - 1):
                continue

            prof = np.array([gray[int(round(y)), int(round(x))] for x, y in zip(sx, sy)], dtype=np.float32)
            signs = np.sign(prof - target)
            crossings = np.where(np.diff(signs) != 0)[0]
            if len(crossings) > 0:
                k = crossings[0]
                v0, v1 = prof[k], prof[k + 1]
                t = (target - v0) / (v1 - v0) if abs(v1 - v0) > 1e-5 else 0.5
                sub_pts.append([px + (offsets[k] + t) * normal[0], py + (offsets[k] + t) * normal[1]])
            else:
                sub_pts.append(pts[i])

        return np.array(sub_pts, dtype=np.float32) if sub_pts else pts.astype(np.float32)

    # Fallback to direct contour
    return pts.astype(np.float32)
