#!/usr/bin/env python3
"""Kumpulan metode pengukuran Tahap 4 (9 metode), disalin MEKANIS dari
stage4_battery.py misi grid penuh (hr_test_20261119/mission_fullgrid),
yang sendiri disalin mekanis dari run_stage4_search.py. Isi fungsi
tidak diubah; di bawah hanya ditambah daftar metode + satu wrapper
untuk pemakaian app.

Metode: LS_KONTUR, RANSAC, CANNY_LS, CANNY_RANSAC, HOUGH,
ZERNIKE_LS, SPLINE_RANSAC, MIC, MCC. Tiap metode menyapu beberapa
nilai parameter di crop yang sama; nilai yang dipakai dipilih oleh
pick_stagnan (kriteria stagnansi 0,01 mm) atau DEFAULTS bila tidak
stagnan. GT tidak pernah masuk ke pemilihan.
"""
import cv2, numpy as np, json, os
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
try:
    from core.scale_utils import scaled_kernel
except ImportError:  # dipakai sebagai modul top-level di luar paket
    from scale_utils import scaled_kernel  # type: ignore
def bilinear(img, xs, ys):
    h, w = img.shape
    x0 = np.floor(xs).astype(int); y0 = np.floor(ys).astype(int)
    x1 = x0 + 1; y1 = y0 + 1
    x0c = np.clip(x0, 0, w - 1); x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1); y1c = np.clip(y1, 0, h - 1)
    fx = xs - x0; fy = ys - y0
    Ia = img[y0c, x0c]; Ib = img[y0c, x1c]; Ic = img[y1c, x0c]; Id = img[y1c, x1c]
    return (Ia * (1 - fx) + Ib * fx) * (1 - fy) + (Ic * (1 - fx) + Id * fx) * fy

def kasa(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    return cx, cy, np.sqrt(max(c + cx ** 2 + cy ** 2, 0.0))

def segment_crop(gray, offset=0, factor=1.0):
    """Segment hole candidates in one crop.

    Args:
        gray: Grayscale crop (the hole should be its largest component).
        offset: Otsu threshold offset (intensity units).
        factor: Upscale factor of this crop vs the native image
            (1.0 for RAW, 4.0 for an x4 SR crop). The blur kernel is
            scaled by it, so the pipeline behaves the same in
            physical units at any scale.

    Polarity: the hole sits at the crop centre. If the centre is dark
    the hole is the dark region (e.g. front-lit frame), so the binary
    image is inverted and the hole becomes the foreground. Without
    this, a dark-hole crop yields zero components and the caller
    crashes on ``max()`` of an empty list.
    """
    ks = scaled_kernel(5, factor)
    blur = cv2.GaussianBlur(gray, (ks, ks), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, bw = cv2.threshold(blur, float(np.clip(otsu + offset, 1, 254)), 255, cv2.THRESH_BINARY)
    h0, w0 = bw.shape
    cy, cx = h0 // 2, w0 // 2
    centre = bw[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
    if float(centre.mean()) < 127.0:
        bw = cv2.bitwise_not(bw)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    H, W = gray.shape; area = H * W; holes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a > 0.60 * area or a < 0.001 * area:
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        per = cv2.arcLength(cnts[0], True)
        if per <= 0 or 4 * np.pi * a / (per * per) < 0.65:
            continue
        holes.append({'cx': float(cent[i][0]), 'cy': float(cent[i][1]),
                      'r': float(np.sqrt(a / np.pi)), 'area': int(a),
                      'contour': cnts[0].reshape(-1, 2).astype(float),
                      'bbox': (x, y, w, h), 'label': i, 'lab': lab})
    return holes

def comp_for_crop(gray, hole0, offset, factor=1.0):
    holes = segment_crop(gray, offset, factor=factor)
    if not holes:
        return None
    d = [np.hypot(h['cx'] - hole0['cx'], h['cy'] - hole0['cy']) for h in holes]
    return holes[int(np.argmin(d))]

def ransac_d(pts, tol, rng, rmax):
    best = None
    for _ in range(300):
        idx = rng.choice(len(pts), 3, replace=False)
        try:
            cx, cy, rr = kasa(pts[idx])
        except Exception:
            continue
        if rr <= 0 or rr > rmax:
            continue
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - rr)
        inl = d < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return np.nan
    return 2 * kasa(pts[best])[2]

def make_masks(N):
    c = (N - 1) / 2.0
    ys, xs = np.mgrid[0:N, 0:N]
    x = (xs - c) / c; y = (ys - c) / c
    r2 = x ** 2 + y ** 2
    return {'x': x, 'y': y, 'r2': r2, 'inside': r2 <= 1.0, 'c': c}

def zernike_edge(patch, M, k_min=20.0):
    f = patch.astype(np.float64); inn = M['inside']
    A11 = (f[inn] * (M['x'][inn] - 1j * M['y'][inn])).sum()
    A20 = (f[inn] * (2 * M['r2'][inn] - 1)).sum()
    if abs(A11) < 1e-9:
        return None
    phi = np.arctan2(A11.imag, A11.real)
    a11r = (A11 * np.exp(-1j * phi)).real
    a20r = (A20 * np.exp(-2j * phi)).real
    if abs(a11r) < 1e-9:
        return None
    l = -a20r / a11r
    if abs(l) > 1.0:
        return None
    px_area = (2.0 / (2 * M['c'])) ** 2 if M['c'] > 0 else 1.0
    k = 3 * a11r * px_area / (2 * max(1e-6, (1 - l ** 2) ** 1.5))
    if abs(k) < k_min:
        return None
    return l, phi

def zernike_points(gray, contour, N, stride=2):
    M = make_masks(N); c = int(M['c'])
    H, W = gray.shape; pts = []
    for (px, py) in contour[::stride]:
        xi, yi = int(round(px)), int(round(py))
        if xi - c < 0 or yi - c < 0 or xi + c >= W or yi + c >= H:
            continue
        out = zernike_edge(gray[yi - c:yi + c + 1, xi - c:xi + c + 1], M)
        if out is None:
            continue
        l, phi = out
        pts.append([xi + l * c * np.cos(phi), yi + l * c * np.sin(phi)])
    return np.array(pts) if pts else np.empty((0, 2))

def canny_points(gray, hole, sigma, factor=1.0):
    ks = scaled_kernel(5, factor)
    blur = cv2.GaussianBlur(gray, (ks, ks), 0)
    med = float(np.median(blur))
    lo = max(0.0, (1 - sigma) * med); hi = min(255.0, (1 + sigma) * med)
    ed = cv2.Canny(blur, lo, hi)
    ys, xs = np.nonzero(ed)
    d = np.hypot(xs - hole['cx'], ys - hole['cy'])
    keep = (d > 0.6 * hole['r']) & (d < 1.45 * hole['r'])
    return np.column_stack([xs[keep], ys[keep]]).astype(float)

def spline_points(gray, hole, factor):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    ccx, ccy, _ = kasa(hole['contour'])
    offs_lr = np.linspace(-5, 5, 21)
    fine_lr = np.arange(-2, 2.001, 0.05)
    pts = []
    for (px, py) in hole['contour'][::4]:
        n = np.array([px - ccx, py - ccy], float)
        nn = np.hypot(*n)
        if nn == 0:
            continue
        n /= nn
        xs = px + offs_lr * factor * n[0]; ys = py + offs_lr * factor * n[1]
        g = np.abs(bilinear(gx, xs, ys) * n[0] + bilinear(gy, xs, ys) * n[1])
        try:
            cs = CubicSpline(offs_lr, g)
        except Exception:
            continue
        gf = cs(fine_lr)
        l_lr = fine_lr[int(np.argmax(gf))]
        pts.append([px + l_lr * factor * n[0], py + l_lr * factor * n[1]])
    return np.array(pts) if pts else np.empty((0, 2))

def mcc_d(contour):
    pts = contour[::2]
    cx, cy, _ = kasa(pts)
    def f(c):
        return np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]).max()
    res = minimize(f, np.array([cx, cy]), method='Nelder-Mead',
                   options={'xatol': 1e-3, 'fatol': 1e-3, 'maxiter': 400})
    return 2 * float(res.fun)

def sweep_methods(gray, factor):
    rng = np.random.default_rng(42)
    holes = segment_crop(gray, 0, factor=factor)
    if not holes:
        # No hole found in this crop (e.g. wrong polarity, empty
        # crop): do NOT crash on max() of an empty list. Return empty
        # sweeps so measure_battery yields NaN for every method and
        # the caller marks the hole INVALID instead of raising.
        return None, {m: {} for m in BATTERY_METHODS}
    hole = max(holes, key=lambda h: h['area'])
    S = {}
    S['LS_KONTUR'] = {s: 2 * kasa(hole['contour'][::s])[2] for s in [1, 2, 4, 8, 16]}
    S['RANSAC'] = {t: ransac_d(hole['contour'], t * factor, rng, hole['r'] * 2)
                   for t in [0.3, 0.5, 1.0, 2.0, 3.0]}
    swl, swr = {}, {}
    for sg in [0.1, 0.2, 0.33, 0.5]:
        pts = canny_points(gray, hole, sg, factor=factor)
        swl[sg] = 2 * kasa(pts)[2] if len(pts) >= 20 else np.nan
        swr[sg] = ransac_d(pts, 1.0 * factor, rng, hole['r'] * 2) if len(pts) >= 20 else np.nan
    S['CANNY_LS'] = swl; S['CANNY_RANSAC'] = swr
    blur = cv2.medianBlur(gray, scaled_kernel(5, factor))
    sw = {}
    for dp in [1, 2]:
        for p2 in [10, 15, 20, 25, 30, 40]:
            cir = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp, int(hole['r']), param1=100,
                                   param2=p2, minRadius=int(0.7 * hole['r']),
                                   maxRadius=int(1.3 * hole['r']))
            if cir is None:
                sw[f'dp{dp}p{p2}'] = np.nan; continue
            cs = cir[0]
            j = int(np.argmin(np.hypot(cs[:, 0] - hole['cx'], cs[:, 1] - hole['cy'])))
            sw[f'dp{dp}p{p2}'] = 2 * float(cs[j][2])
    S['HOUGH'] = sw
    S['ZERNIKE_LS'] = {}
    for N in [5, 7, 9, 11]:
        pts = zernike_points(gray, hole['contour'], factor * (N - 1) + 1)
        S['ZERNIKE_LS'][N] = 2 * kasa(pts)[2] if len(pts) >= 12 else np.nan
    spts = spline_points(gray, hole, factor)
    S['SPLINE_RANSAC'] = {t: ransac_d(spts, t * factor, rng, hole['r'] * 2)
                          for t in [0.5, 1.0, 2.0]} if len(spts) >= 20 else {0.5: np.nan, 1.0: np.nan, 2.0: np.nan}
    swi, swc = {}, {}
    for off in [-10, -5, 0, 5, 10]:
        comp = comp_for_crop(gray, hole, off, factor=factor)
        if comp is None:
            swi[off] = swc[off] = np.nan; continue
        x, y, w, h = comp['bbox']
        mask = (comp['lab'][y:y + h, x:x + w] == comp['label']).astype(np.uint8)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        swi[off] = 2 * float(dist.max())
        swc[off] = mcc_d(comp['contour'])
    S['MIC'] = swi; S['MCC'] = swc
    return hole, S

def pick_stagnan(sweep, mm_per_px, default):
    keys = list(sweep.keys()); vals = [sweep[k] for k in keys]
    for i, k in enumerate(keys):
        if np.isnan(vals[i]) or i == len(keys) - 1:
            continue
        later = [v for v in vals[i + 1:] if not np.isnan(v)]
        if later and all(abs(v - vals[i]) * mm_per_px <= 0.01 for v in later):
            return k, 'STAGNAN'
    return default, 'TIDAK STAGNAN (default)'

DEFAULTS = {'LS_KONTUR': 1, 'RANSAC': 1.0, 'CANNY_LS': 0.33, 'CANNY_RANSAC': 0.33,
            'HOUGH': 'dp1p30', 'ZERNIKE_LS': 5, 'SPLINE_RANSAC': 1.0, 'MIC': 0, 'MCC': 0}


BATTERY_METHODS = ["LS_KONTUR", "RANSAC", "CANNY_LS", "CANNY_RANSAC",
                   "HOUGH", "ZERNIKE_LS", "SPLINE_RANSAC", "MIC", "MCC"]


def measure_battery(gray, factor, mm_per_px_swept):
    """Run the full stage-4 battery on one hole crop.

    Args:
        gray: grayscale crop (the hole must be its largest component).
        factor: upscale factor of this crop vs the native image
            (1.0 for RAW, 4.0 for an x4 SR crop).
        mm_per_px_swept: mm per pixel IN THIS CROP's pixel domain
            (native scale / factor); used only by the stagnation
            criterion, exactly as in the mission battery.

    Returns:
        dict method -> (diameter_px_in_crop_domain, pick, status).
        Diameter may be NaN when a method fails on the crop.
    """
    _hole, sweeps = sweep_methods(gray, factor)
    out = {}
    for method in BATTERY_METHODS:
        sweep = sweeps[method]
        pick, status = pick_stagnan(sweep, mm_per_px_swept, DEFAULTS[method])
        out[method] = (float(sweep.get(pick, float("nan"))), pick, status)
    return out
