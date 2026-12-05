#!/usr/bin/env python3
"""PIPELINE LENGKAP tes terang 10L — SATU FILE.

Ini kode yang dipakai untuk menghitung tes terang 10L Eril, 4 Desember 2026
(webcam 4K, tinggi 10L, fokus 466 di calib_w_plat, saturation 0, contrast 33).
Digabung dari 4 script yang benar-benar dijalankan di
~/workspace/tes_terang_10l/ (calib.py, measure_terang.py, esf_terang.py,
summarize_terang.py) + fungsi yang mereka impor dari repo lain
(mic.py + scale_params.py dari skripsi-clean/src,
plate_detection.py dari skripsi_audit/repo/core).

Perbedaan dari script asli (hanya ini, isinya sama persis):
  - posisi lubang acuan (hole_px_4K) disisipkan langsung sebagai REF_CENTERS,
    asalnya dari claim_audit_29nov_v2/plat_001110_anotasi_GT_baru.json.
  - fungsi-fungsi impor disisipkan di file ini (tidak ada import dari repo lain).
  - satu main() menjalankan semua langkah: calib -> ukur -> ringkas -> ESF.

ATURAN MENGIKAT:
  - GT penilaian HANYA GT baru VMS (SmartScope PT XYZ). GT penggaris lama
    TIDAK dipakai. GT VMS (mm): L01 14.159; L02 15.165; L03 3.183; L04 6.194;
    L05 13.143; L06 7.167; L07 10.185; L08 10.650; L09 5.163; L10 8.157;
    L11 12.089.
  - Toleransi: GT < 5 mm -> +-0,05; 5-10 mm -> +-0,1; GT > 10 mm -> +-0,2.
  - DILARANG pakai GT sebagai rumus perbaikan hasil (no scale2, no bias
    correction). Pengukuran mentah apa adanya; GT hanya untuk penilaian.

STRUKTUR FOLDER (di BASE, default /home/hatch/workspace/tes_terang_10l):
  16v/ 17v/ 17v_-3E/ 18v/ 18v_rev/  = foto tes (PNG per foto)
  calib_10l_bottom/  calib_w_plat_10L/  = foto papan catur kalibrasi
  Hasil: calibs.json, measurements_terang.csv, summary_terang.csv,
  summary_per_photo.csv, esf_terang.csv, crops per setting di <setting>/crops/

CARA JALAN:
  python3 pipeline_tes_terang_10l.py              # semua langkah
  python3 pipeline_tes_terang_10l.py --step calib
  python3 pipeline_tes_terang_10l.py --step measure
  python3 pipeline_tes_terang_10l.py --step summarize
  python3 pipeline_tes_terang_10l.py --step esf
  python3 pipeline_tes_terang_10l.py --base /jalan/ke/folder
Butuh: python3, opencv-python (cv2), numpy, pandas. Tidak butuh GPU.
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import sys

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

from collections import Counter
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# KONFIG
# ---------------------------------------------------------------------------
BASE = "/home/hatch/workspace/tes_terang_10l"
LIDS = [f"L{i:02d}" for i in range(1, 12)]
GT_VMS = {"L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
          "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
          "L09": 5.163, "L10": 8.157, "L11": 12.089}
SETTINGS = ["16v", "17v", "17v_-3E", "18v", "18v_rev"]
CROP_FACTOR = 3.1
SQUARE_MM = 35.0  # sisi kotak papan catur kalibrasi (mm)
# Posisi lubang acuan di foto 4K 001110 (plat_001110_anotasi_GT_baru.json).
REF_CENTERS = {"L01": (2117, 602), "L02": (1461, 617), "L03": (1736, 710),
               "L04": (1967, 755), "L05": (1704, 902), "L06": (2175, 958),
               "L07": (1473, 991), "L08": (1907, 1043), "L09": (1688, 1300),
               "L10": (1439, 1324), "L11": (2137, 1339)}
MEASURE_COLUMNS = ["setting", "folder", "photo_file", "photo_number",
                   "orientation_measured_deg", "calibration", "mm_per_px",
                   "hole_id", "d_px", "d_mm", "gt_mm", "bias_mm", "pass"]


def tol(gt):
    return 0.05 if gt < 5 else (0.1 if gt <= 10 else 0.2)


def snap90(deg):
    return int(round(deg / 90.0) * 90) % 360


# ---------------------------------------------------------------------------
# scale_params.py (skripsi-clean/src) — parameter yang di-scale dgn faktor gambar
# ---------------------------------------------------------------------------
def odd_kernel(base_k, scale):
    """Kernel (ganjil) yang di-scale. base_k=5, scale=4 -> 21."""
    k = int(round(float(base_k) * float(scale)))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def scaled_area(base_area, scale):
    """Ambang luas yang di-scale (kuadrat). base 30, scale=4 -> 480."""
    return float(base_area) * float(scale) * float(scale)


def mic_kernel_params(scale):
    """Parameter MIC untuk satu skala gambar. scale=1.0 -> (5, 5, 30)."""
    s = float(scale)
    return {"blur_k": odd_kernel(5, s), "close_k": odd_kernel(5, s),
            "min_area": scaled_area(30, s)}


# ---------------------------------------------------------------------------
# mic.py (skripsi-clean/src) — Pengukuran MIC (Maximum Inscribed Circle)
# MIC = lingkaran terbesar yang muat seluruhnya di dalam siluet lubang.
# distance transform HARUS pakai DIST_MASK_PRECISE (Euclidean eksak);
# chamfer 5x5 meremehkan jarak ~1,3% = MIC mengecil sistematis ~0,1 mm.
# ---------------------------------------------------------------------------
def maximum_inscribed_circle(mask):
    """MIC dari mask biner. Kembalikan (cx, cy, radius_px) atau None."""
    if mask is None or mask.size == 0 or not np.any(mask):
        return None
    binary = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if max_val <= 0:
        return None
    cx, cy = float(max_loc[0]), float(max_loc[1])
    radius = float(max_val)

    # Perhalusan parabola puncak di kedua sumbu.
    h, w = dist.shape
    ix, iy = int(max_loc[0]), int(max_loc[1])

    def _peak_offset(fm, f0, fp):
        denom = fm - 2.0 * f0 + fp
        if denom >= 0:
            return 0.0, f0
        offset = 0.5 * (fm - fp) / denom
        offset = float(np.clip(offset, -1.0, 1.0))
        peak = f0 - 0.25 * (fm - fp) * offset
        return offset, float(peak)

    dx = dy = 0.0
    peak_x = peak_y = radius
    if 0 < ix < w - 1:
        dx, peak_x = _peak_offset(float(dist[iy, ix - 1]), radius,
                                  float(dist[iy, ix + 1]))
    if 0 < iy < h - 1:
        dy, peak_y = _peak_offset(float(dist[iy - 1, ix]), radius,
                                  float(dist[iy + 1, ix]))
    radius = 0.5 * (peak_x + peak_y)
    return cx + dx, cy + dy, radius


def segment_hole_mask(gray_roi, scale=1.0):
    """Segmentasi siluet lubang di dalam satu ROI (crop). Otsu -> closing ->
    komponen terdekat pusat ROI = lubang target. Kembalikan mask uint8."""
    kp = mic_kernel_params(scale)
    blur = cv2.GaussianBlur(gray_roi, (kp["blur_k"], kp["blur_k"]), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (kp["close_k"], kp["close_k"])),
    )
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None
    centre = np.array([w / 2.0, h / 2.0])
    best_label, best_dist = None, None
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < kp["min_area"]:
            continue
        d = float(np.hypot(*(centroids[label] - centre)))
        if best_dist is None or d < best_dist:
            best_label, best_dist = label, d
    if best_label is None:
        return None
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def measure_hole_mic(image, roi=None, scale=1.0):
    """Ukur diameter MIC satu lubang. Kembalikan dict diameter_px, dll."""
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
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = segment_hole_mask(gray, scale=scale)
    if mask is None:
        return {"error": "Hole silhouette not found in ROI."}
    result = maximum_inscribed_circle(mask)
    if result is None:
        return {"error": "MIC computation failed (empty silhouette)."}
    cx, cy, radius = result
    return {"center_x": float(rx + cx), "center_y": float(ry + cy),
            "radius_px": float(radius), "diameter_px": float(2.0 * radius)}

# ---------------------------------------------------------------------------
# plate_detection.py (skripsi_audit/repo/core) — deteksi plat + lubang.
# Hanya fungsi yang dipakai pipeline ini. Koordinat selalu dalam px frame.
# ---------------------------------------------------------------------------
def _plate_from_binary(dark_binary, total_area, relaxed=False):
    """Pilih kontur plat dari citra biner objek gelap (RETR_CCOMP, top-level)."""
    contours, hierarchy = cv2.findContours(
        dark_binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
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
        candidates.sort(key=lambda item: -item[1])
    else:
        candidates.sort(key=lambda item: item[0])
    return candidates[0][2], candidates[0][3]


def find_plate_roi(gray):
    """Mask interior plat (erosi), kontur luar, bounding box. Pass 1 threshold
    tetap 90; bila gagal, pass 2 Otsu + batas bentuk longgar."""
    h, w = gray.shape[:2]
    total_area = float(h * w)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    found = None
    _, dark_binary = cv2.threshold(blur, 90, 255, cv2.THRESH_BINARY_INV)
    found = _plate_from_binary(dark_binary, total_area, relaxed=False)
    if found is None:
        _, otsu_binary = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        found = _plate_from_binary(otsu_binary, total_area, relaxed=True)
    if found is None:
        return None, None, None
    plate_contour, bbox = found
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [plate_contour], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    inner_mask = cv2.erode(mask, kernel, iterations=2)
    return inner_mask, plate_contour, bbox


def detect_holes_full_frame(image, min_area=30.0, max_area=2000000.0):
    """Deteksi blob lubang terang di seluruh frame (tanpa mask plat).
    Fallback bila siluet plat tidak bisa diisolasi."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_val, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contour_pool = []
    for threshold in (int(otsu_val), 128, 150, 180):
        _, binary = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
        holes.append({"center": [float(cx), float(cy)],
                      "size": float(radius * 2.0), "radius": float(radius),
                      "area": float(cv2.contourArea(contour)), "contour": contour})
    holes.sort(key=lambda item: (round(item["center"][1] / 60.0), item["center"][0]))
    return holes


def detect_plate_and_holes(image, min_area=30.0, max_area=2000000.0):
    """Pipeline siluet plat + kontur multi-threshold (Register Plate)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    plate_mask, plate_contour, bbox = find_plate_roi(gray)
    if plate_mask is None:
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
            inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
        holes.append({"center": [float(cx), float(cy)],
                      "size": float(radius * 2.0), "radius": float(radius),
                      "area": float(cv2.contourArea(contour)), "contour": contour})
    holes.sort(key=lambda item: (round(item["center"][1] / 60.0), item["center"][0]))
    return {"plate_mask": plate_mask, "plate_contour": plate_contour,
            "plate_bbox": bbox, "holes": holes, "error": None}


def _ordered_plate_quad(contour):
    """Empat sudut plat yang terurut konsisten (untuk matching proyektif)."""
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
    points = approx.reshape(-1, 2).astype(np.float32) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(contour))
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    start = int(np.argmin(points[:, 0] + points[:, 1]))
    points = np.roll(points, -start, axis=0)
    if points[1, 0] < points[-1, 0]:
        points = points[[0, 3, 2, 1]]
    return points.astype(np.float32)


def map_reference_holes_to_live(registration, live_plate_contour):
    """Proyeksikan pusat lubang registrasi ke frame live via segi empat plat."""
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


def _expected_sizes(registration, live_holes):
    """Ukuran lubang yang diharapkan (px) dari registrasi."""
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


def _global_match(projected, live_holes, expected_sizes):
    """Matching satu-satu, greedy global berdasarkan jarak menaik."""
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


def _match_score(matched, projected, live_holes):
    """(jumlah cocok, jarak rata-rata) — lebih banyak menang, lalu jarak kecil."""
    if not matched:
        return 0, float("inf")
    dists = [float(np.hypot(live_holes[j]["center"][0] - projected[i][0],
                            live_holes[j]["center"][1] - projected[i][1]))
             for i, j in matched.items()]
    return len(matched), float(np.mean(dists))


def map_reference_oriented(registration, live_plate_contour, live_holes):
    """Proyeksikan pusat registrasi dengan mencoba 4 rotasi segi empat live."""
    reference_polygon = registration.get("plate_boundary_polygon") or []
    holes = registration.get("holes") or []
    if len(reference_polygon) < 4 or live_plate_contour is None or not holes:
        return None
    ref_contour = np.asarray(reference_polygon, dtype=np.float32).reshape(-1, 1, 2)
    ref_quad = _ordered_plate_quad(ref_contour)
    live_quad = _ordered_plate_quad(live_plate_contour)
    centers = np.asarray([h.get("center", [0, 0]) for h in holes],
                         dtype=np.float32).reshape(-1, 1, 2)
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
        results.append({"rotation_deg": k * 90, "centers": projected,
                        "matched": matched, "count": count, "mean_dist": mean_d})
    if not results:
        return None
    results.sort(key=lambda r: (-r["count"], r["mean_dist"]))
    best = results[0]
    ambiguous = False
    if len(results) > 1:
        second = results[1]
        if (second["count"] == best["count"]
                and second["mean_dist"] <= best["mean_dist"] * 1.15 + 2.0
                and second["matched"] != best["matched"]):
            ambiguous = True
    return {"centers": best["centers"], "matched": best["matched"],
            "rotation_deg": best["rotation_deg"], "ambiguous": ambiguous,
            "count": best["count"], "mean_dist": best["mean_dist"]}


def match_hole_pattern(ref_centers, live_centers, ratio_tol=0.05):
    """Cocokkan dua pola pusat lubang tanpa poligon plat (affine dari segitiga
    acuan, lalu verifikasi jumlah inlier). Dipakai pipeline ini untuk
    menetapkan identitas L01..L11 pada lubang yang terdeteksi.
    Kembalikan {"mapping": {ref_idx: live_idx}, "inliers": int,
    "ambiguous": bool} atau None."""
    ref = np.asarray(ref_centers, dtype=np.float64)
    live = np.asarray(live_centers, dtype=np.float64)
    if len(ref) < 3 or len(live) < 3:
        return None

    def _nn_scale(pts):
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        return float(np.median(d.min(axis=1)))

    gate = max(10.0, 0.30 * _nn_scale(live))
    centroid = ref.mean(axis=0)
    i0 = int(np.argmax(np.linalg.norm(ref - centroid, axis=1)))
    i1 = int(np.argmax(np.linalg.norm(ref - ref[i0], axis=1)))
    line = ref[i1] - ref[i0]
    rel = ref - ref[i0]
    cross_z = line[0] * rel[:, 1] - line[1] * rel[:, 0]
    dists = np.abs(cross_z) / (np.linalg.norm(line) + 1e-9)
    i2 = int(np.argmax(dists))
    tri_ref_idx = [i0, i1, i2]
    tri_ref = ref[tri_ref_idx]
    ref_sides = sorted([float(np.linalg.norm(tri_ref[0] - tri_ref[1])),
                        float(np.linalg.norm(tri_ref[1] - tri_ref[2])),
                        float(np.linalg.norm(tri_ref[2] - tri_ref[0]))])
    if ref_sides[0] <= 0:
        return None
    ref_ratios = np.array(ref_sides) / ref_sides[2]
    candidates = []
    n = len(live)
    for a in range(n):
        for b in range(a + 1, n):
            for c in range(b + 1, n):
                tri = live[[a, b, c]]
                sides = sorted([float(np.linalg.norm(tri[0] - tri[1])),
                                float(np.linalg.norm(tri[1] - tri[2])),
                                float(np.linalg.norm(tri[2] - tri[0]))])
                if sides[0] <= 0:
                    continue
                ratios = np.array(sides) / sides[2]
                if np.max(np.abs(ratios - ref_ratios)) > ratio_tol:
                    continue
                candidates.append((a, b, c))
    if not candidates:
        return None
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
    mapping = {i: int(nearest[i]) for i in range(len(ref)) if dist[i] <= gate}
    by_live = {}
    for i, j in mapping.items():
        if j not in by_live or dist[i] < by_live[j][0]:
            by_live[j] = (float(dist[i]), i)
    mapping = {i: j for j, (_d, i) in by_live.items()}
    return {"mapping": mapping, "inliers": len(mapping), "ambiguous": ambiguous}

# ---------------------------------------------------------------------------
# detect_holes_dark (measure_terang.py) — deteksi lubang foto GELAP (16v).
# find_plate_roi normal gagal karena backlight redup: plat gelap tidak
# terpisah dari meja gelap. Cara: Otsu -> kontur terang terbesar = backlight
# -> anak gelap terbesar di dalamnya = plat -> deteksi lubang di dalam mask
# plat. Diverifikasi: 11/11 inlier pattern-match pada 16v/10,15,20,25,29.
# ---------------------------------------------------------------------------
def detect_holes_dark(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, b = cv2.threshold(blur, otsu, 255, cv2.THRESH_BINARY)
    cnts, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(cnts) == 0:
        return [], "hierarki kosong"
    hier = hier[0]
    big = int(np.argmax([cv2.contourArea(c) for c in cnts]))
    children = [i for i in range(len(cnts)) if hier[i][3] == big]
    if not children:
        return [], "backlight tidak punya anak"
    plate_idx = max(children, key=lambda i: cv2.contourArea(cnts[i]))
    if cv2.contourArea(cnts[plate_idx]) < 100000:
        return [], "plat tidak ketemu"
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [cnts[plate_idx]], -1, 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.erode(mask, kernel, iterations=2)
    blur5 = cv2.GaussianBlur(gray, (5, 5), 0)
    pool = []
    for t in (int(otsu), 80, 100, 120):
        _, bb = cv2.threshold(blur5, t, 255, cv2.THRESH_BINARY)
        inside = cv2.bitwise_and(bb, bb, mask=mask)
        cs, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            if 30 <= a <= 2000000:
                pool.append(c)
    uniq = []
    for c in pool:
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if not any(np.hypot(cx - u[0], cy - u[1]) < 8.0 for u in uniq):
            uniq.append((cx, cy, r, c))
    holes = [{"center": [float(cx), float(cy)], "radius": float(r),
              "area": float(cv2.contourArea(c)), "contour": c}
             for cx, cy, r, c in uniq]
    holes.sort(key=lambda h: (round(h["center"][1] / 60.0), h["center"][0]))
    return holes, f"dark-hierarchy otsu={otsu:.0f} kandidat={len(holes)}"


# ---------------------------------------------------------------------------
# LANGKAH 1 — KALIBRASI (calib.py)
# mm/px dari papan catur: cv2.findChessboardCornersSB pola (6,4), square
# 35.0 mm, mm/px per kotak = 35 / panjang sisi rata-rata; median per foto,
# lalu median per folder. Output: calibs.json
# ---------------------------------------------------------------------------
def board_mmpp(path):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, "GAGAL baca"
    ok, corners = cv2.findChessboardCornersSB(
        gray, (6, 4), cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None, "pola TIDAK terdeteksi"
    pts = corners.reshape(4, 6, 2)
    vals = []
    for r in range(3):
        for c in range(5):
            top = np.linalg.norm(pts[r, c + 1] - pts[r, c])
            bot = np.linalg.norm(pts[r + 1, c + 1] - pts[r + 1, c])
            lef = np.linalg.norm(pts[r + 1, c] - pts[r, c])
            rig = np.linalg.norm(pts[r + 1, c + 1] - pts[r, c + 1])
            mx = SQUARE_MM / ((top + bot) / 2)
            my = SQUARE_MM / ((lef + rig) / 2)
            vals.append((mx + my) / 2)
    return float(np.median(vals)), f"OK n_kotak={len(vals)}"


def run_calibration(base):
    out = {}
    for folder in ["calib_10l_bottom", "calib_w_plat_10L"]:
        files = sorted(glob.glob(os.path.join(base, folder, "*.png")))
        per_photo = {}
        for f in files:
            name = os.path.basename(f)
            mmpp, log = board_mmpp(f)
            print(f"{folder}/{name}: {log}" + (f" mmpp={mmpp:.5f}" if mmpp else ""),
                  flush=True)
            if mmpp is not None:
                per_photo[name] = mmpp
        vals = list(per_photo.values())
        med = float(np.median(vals)) if vals else None
        out[folder] = {"per_photo": per_photo, "median_mmpp": med,
                       "n_ok": len(vals), "n_total": len(files)}
        print(f"{folder}: median mm/px = {med:.5f} (dari {len(vals)}/{len(files)} foto)"
              if med else f"{folder}: TIDAK ADA mm/px", flush=True)
    b = out["calib_10l_bottom"]["median_mmpp"]
    w = out["calib_w_plat_10L"]["median_mmpp"]
    if b and w:
        diff = w - b
        print(f"SELISIH (dengan plat - bottom): {diff:+.5f} mm/px "
              f"({diff/b*100:+.2f}% dari bottom)", flush=True)
        print(f"Dampak relatif pada diameter terukur: {diff/b*100:+.2f}% "
              f"(~{15.0*diff/b:+.3f} mm pada lubang 15 mm, "
              f"~{3.0*diff/b:+.3f} mm pada lubang 3 mm)", flush=True)
    with open(os.path.join(base, "calibs.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("Tersimpan: calibs.json", flush=True)
    return out


# ---------------------------------------------------------------------------
# LANGKAH 2 — UKUR (measure_terang.py)
# Per foto: deteksi 11 lubang -> pattern-match ke acuan -> cross-check urutan
# diameter vs GT VMS -> crop sisi round(3.1*d_px) -> MIC_PY (scale=1.0) ->
# d_mm dihitung DUA KALI (mm/px calib bottom DAN mm/px calib dengan plat).
# TIDAK ADA koreksi ke GT: pengukuran mentah apa adanya.
# Output: measurements_terang.csv (satu baris per lubang per kalibrasi).
# ---------------------------------------------------------------------------
def process_photo(job):
    """Satu foto -> (rows, logline). job = (base, setting, num, calibs)."""
    base, setting, num, calibs = job
    photo_id = f"{setting}_{num}"
    path = os.path.join(base, setting, f"{num}.png")
    crop_dir = os.path.join(base, setting, "crops")
    os.makedirs(crop_dir, exist_ok=True)
    try:
        ref_centers = [tuple(REF_CENTERS[l]) for l in LIDS]
        img = cv2.imread(path)
        if img is None:
            return [], f"{photo_id}: GAGAL baca foto"
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if setting == "16v":
            holes, det_info = detect_holes_dark(img)
            det_tag = f" [dark:{det_info}]"
        elif setting == "17v_-3E":
            holes = detect_holes_full_frame(img)
            det_tag = f" [fullframe:{len(holes)}]"
        else:
            det = detect_plate_and_holes(img)
            holes = det.get("holes", [])
            det_tag = ""
        if len(holes) < 11:
            return [], f"{photo_id}: GAGAL deteksi {len(holes)}/11 lubang{det_tag}"
        live = [tuple(h["center"]) for h in holes]
        pat = match_hole_pattern(ref_centers, live)
        if pat is None or pat["inliers"] != 11:
            return [], f"{photo_id}: GAGAL pattern-match {pat}"
        rank_live = [LIDS[i] for i in sorted(
            range(11), key=lambda i: -holes[pat["mapping"][i]]["radius"])]
        rank_gt = [LIDS[i] for i in sorted(range(11), key=lambda i: -GT_VMS[LIDS[i]])]
        if rank_live != rank_gt:
            return [], (f"{photo_id}: GAGAL cross-check urutan diameter "
                       f"live={rank_live} gt={rank_gt}")
        src = np.array(ref_centers, dtype=np.float64)
        dst = np.array([live[pat["mapping"][i]] for i in range(11)],
                       dtype=np.float64)
        A = np.column_stack([src, np.ones(11)])
        coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
        M = coef[:2, :].T
        ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        orient = snap90(ang)
        rows = []
        n_clip = 0
        for i, lid in enumerate(LIDS):
            h = holes[pat["mapping"][i]]
            cx, cy = h["center"]
            d_px = 2.0 * h["radius"]
            side = int(round(CROP_FACTOR * d_px))
            x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(gray.shape[1], x0 + side), min(gray.shape[0], y0 + side)
            if (x0c, y0c) != (x0, y0) or x1c - x0c != side or y1c - y0c != side:
                n_clip += 1
            crop = gray[y0c:y1c, x0c:x1c]
            cpath = os.path.join(crop_dir, f"4K_{setting}_{num}_{lid}.png")
            if not os.path.exists(cpath):
                cv2.imwrite(cpath, crop)
            res = measure_hole_mic(crop, scale=1.0)
            gt = GT_VMS[lid]
            t = tol(gt)
            for calib_name, mmpp in calibs.items():
                if "diameter_px" in res and math.isfinite(res["diameter_px"]):
                    dpx = float(res["diameter_px"])
                    dmm = dpx * mmpp
                    bias = dmm - gt
                    rows.append([setting, setting, f"{num}.png", num, orient,
                                 calib_name, f"{mmpp:.5f}", lid,
                                 f"{dpx:.2f}", f"{dmm:.4f}", gt,
                                 f"{bias:+.4f}", 1 if abs(bias) <= t else 0])
                else:
                    rows.append([setting, setting, f"{num}.png", num, orient,
                                 calib_name, f"{mmpp:.5f}", lid,
                                 "", "", gt, "", 0])
        logline = (f"{photo_id}: OK orient={orient} rows={len(rows)} "
                   f"clipped={n_clip}{det_tag}")
        return rows, logline
    except Exception as e:
        import traceback
        return [], f"{photo_id}: EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()}"


def load_done(out_path):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                done.add((row["setting"], row["photo_number"],
                          row["hole_id"], row["calibration"]))
    return done


def run_measure(base):
    calibs = json.load(open(os.path.join(base, "calibs.json")))
    mmpp_bottom = calibs["calib_10l_bottom"]["median_mmpp"]
    mmpp_plat = calibs["calib_w_plat_10L"]["median_mmpp"]
    if not mmpp_bottom or not mmpp_plat:
        raise RuntimeError("mm/px kalibrasi belum ada — jalankan langkah calib dulu")
    cal_map = {"calib_bottom": mmpp_bottom, "calib_w_plat": mmpp_plat}
    print(f"mm/px bottom={mmpp_bottom:.5f}  w_plat={mmpp_plat:.5f}", flush=True)
    out_path = os.path.join(base, "measurements_terang.csv")
    jobs = []
    for setting in SETTINGS:
        for f in sorted(glob.glob(os.path.join(base, setting, "*.png"))):
            num = int(os.path.splitext(os.path.basename(f))[0])
            jobs.append((base, setting, num, cal_map))
    print(f"total foto: {len(jobs)}", flush=True)
    done = load_done(out_path)
    print(f"baris sudah ada (resume-skip): {len(done)}", flush=True)
    have = Counter((k[0], k[1]) for k in done)
    need_per_photo = 11 * 2  # 11 lubang x 2 kalibrasi
    jobs = [j for j in jobs if have.get((j[1], str(j[2])), 0) < need_per_photo]
    print(f"foto tersisa setelah resume-skip: {len(jobs)}", flush=True)
    new_file = not os.path.exists(out_path)
    fout = open(out_path, "a", newline="")
    w = csv.writer(fout)
    if new_file:
        w.writerow(MEASURE_COLUMNS)
    n_new = 0
    n_skip = 0
    with Pool(4) as pool:
        for rows, logline in pool.imap_unordered(process_photo, jobs):
            print(logline, flush=True)
            for row in rows:
                key = (row[0], str(row[3]), row[7], row[5])
                if key in done:
                    n_skip += 1
                    continue
                w.writerow(row)
                done.add(key)
                n_new += 1
            fout.flush()
    fout.close()
    print(f"SELESAI: baris baru={n_new} dilewati(resume)={n_skip} -> {out_path}",
          flush=True)

# ---------------------------------------------------------------------------
# LANGKAH 3 — RINGKAS (summarize_terang.py)
# Per setting x kalibrasi: Bias, MAE, SD (ddof=1), MaxAE, jumlah lolos.
# Per foto: lolos dari 11, MAE, bias. GT VMS saja, tanpa koreksi.
# Output: summary_terang.csv, summary_per_photo.csv
# ---------------------------------------------------------------------------
def run_summarize(base):
    M = pd.read_csv(os.path.join(base, "measurements_terang.csv"))
    print(f"baris: {len(M)}  foto: {M.groupby(['setting', 'photo_number']).ngroups}  "
          f"setting: {sorted(M['setting'].unique())}")
    print(f"baris kosong (MIC gagal): {M['d_mm'].isna().sum()}")
    print()
    rows = []
    for (setting, calib), g in M.groupby(["setting", "calibration"]):
        gg = g.dropna(subset=["d_mm"])
        bias = gg["bias_mm"]
        n_photo = gg.groupby("photo_number").ngroups
        per_photo_pass = gg.groupby("photo_number")["pass"].sum()
        rows.append({"setting": setting, "calibration": calib,
                     "mm_per_px": float(g["mm_per_px"].iloc[0]),
                     "n_foto": n_photo, "n_ukur": len(gg),
                     "bias_mm": bias.mean(), "mae_mm": bias.abs().mean(),
                     "sd_mm": bias.std(ddof=1), "maxae_mm": bias.abs().max(),
                     "lolos_total": int(gg["pass"].sum()),
                     "lolos_dari": len(gg),
                     "foto_lolos_11_11": int((per_photo_pass == 11).sum()),
                     "foto_lolos_rata": float(per_photo_pass.mean()),
                     "foto_lolos_min": int(per_photo_pass.min()),
                     "foto_lolos_max": int(per_photo_pass.max())})
    S = pd.DataFrame(rows).sort_values(["setting", "calibration"])
    S.to_csv(os.path.join(base, "summary_terang.csv"), index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    pr = []
    for (setting, calib, num), g in M.groupby(["setting", "calibration", "photo_number"]):
        gg = g.dropna(subset=["d_mm"])
        pr.append({"setting": setting, "calibration": calib, "photo_number": num,
                   "orientation": int(g["orientation_measured_deg"].iloc[0]),
                   "bias_mm": gg["bias_mm"].mean(),
                   "mae_mm": gg["bias_mm"].abs().mean(),
                   "lolos": int(gg["pass"].sum())})
    P = pd.DataFrame(pr).sort_values(["setting", "calibration", "photo_number"])
    P.to_csv(os.path.join(base, "summary_per_photo.csv"), index=False)
    print("=== per foto (kalib w_plat saja) ===")
    print(P[P["calibration"] == "calib_w_plat"].to_string(index=False,
          float_format=lambda x: f"{x:.4f}"))
    print()
    print("=== bias rata-rata per lubang (mm), kalib w_plat ===")
    W = M[M["calibration"] == "calib_w_plat"].dropna(subset=["d_mm"])
    piv = W.pivot_table(index="hole_id", columns="setting", values="bias_mm",
                        aggfunc="mean")
    print(piv.to_string(float_format=lambda x: f"{x:+.3f}"))
    print()
    print("=== MAE per lubang (mm), kalib w_plat ===")
    piv2 = W.pivot_table(index="hole_id", columns="setting", values="bias_mm",
                         aggfunc=lambda s: s.abs().mean())
    print(piv2.to_string(float_format=lambda x: f"{x:.3f}"))


# ---------------------------------------------------------------------------
# LANGKAH 4 — ESF (esf_terang.py)
# Per crop: terang plateau (median dalam), gelap plateau (median luar),
# fraksi saturasi (>=250) di dalam lubang, radius Otsu, radius ESF-50%,
# lebar transisi 10-90%, geser tepi lawan GT VMS (px dan mm).
# mm/px = kalib w_plat. Sampel: 3 foto per setting (satu per orientasi,
# ambil nomor terkecil tiap orientasi), semua 11 lubang.
# Output: esf_terang.csv + ringkasan per setting.
# ---------------------------------------------------------------------------
def radial_profile(img, cx, cy, r_max):
    h, w = img.shape
    thetas = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    out = np.zeros(r_max + 1)
    for r in range(r_max + 1):
        xs = np.clip(np.round(cx + r * ct).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r * st).astype(int), 0, h - 1)
        out[r] = img[ys, xs].mean()
    return out


def cross_radius(rp, level):
    idx = np.where((rp[:-1] > level) & (rp[1:] <= level))[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    y0, y1 = rp[i], rp[i + 1]
    return i + (level - y0) / (y1 - y0) if y1 != y0 else float(i)


def analyze_crop(path, hole, mmpp):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw, 8)
    if n < 2:
        return None
    h, w = img.shape
    best, bestd = None, 1e18
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 50:
            continue
        d = (cent[i][0] - w / 2) ** 2 + (cent[i][1] - h / 2) ** 2
        if d < bestd:
            bestd, best = d, i
    if best is None:
        return None
    cx, cy = cent[best]
    otsu_r = (stats[best, cv2.CC_STAT_AREA] / np.pi) ** 0.5
    rmax = min(int(otsu_r) + 40, int(min(cx, cy, w - cx, h - cy)) - 1)
    if rmax <= int(otsu_r) + 5:
        return None
    rp = radial_profile(img, cx, cy, rmax)
    dark = float(np.median(rp[int(otsu_r) + 20:]))
    bright = float(np.median(rp[: max(3, int(otsu_r * 0.5))]))
    mid = (dark + bright) / 2
    esf50_r = cross_radius(rp, mid)
    r90 = cross_radius(rp, dark + 0.9 * (bright - dark))
    r10 = cross_radius(rp, dark + 0.1 * (bright - dark))
    width = (r10 - r90) if np.isfinite(r10) and np.isfinite(r90) else np.nan
    sat_frac = float((img[int(cy - otsu_r * 0.5):int(cy + otsu_r * 0.5),
                          int(cx - otsu_r * 0.5):int(cx + otsu_r * 0.5)] >= 250).mean())
    otsu_thr, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    true_r = (GT_VMS[hole] / 2) / mmpp
    return {"hole": hole, "true_r_px": true_r, "otsu_r_px": otsu_r,
            "esf50_r_px": esf50_r,
            "shift_esf50_px": esf50_r - true_r,
            "shift_esf50_mm": (esf50_r - true_r) * 2 * mmpp,
            "shift_otsu_px": otsu_r - true_r,
            "width_10_90_px": width,
            "bright": bright, "dark": dark, "otsu_thr": otsu_thr,
            "sat_frac": sat_frac}


def run_esf(base):
    calibs = json.load(open(os.path.join(base, "calibs.json")))
    mmpp = calibs["calib_w_plat_10L"]["median_mmpp"]
    rows = []
    for setting in SETTINGS:
        P = pd.read_csv(os.path.join(base, "summary_per_photo.csv"))
        sub = P[(P["setting"] == setting) & (P["calibration"] == "calib_w_plat")]
        picks = sub.groupby("orientation")["photo_number"].min()
        for orient, num in picks.items():
            for lid in GT_VMS:
                path = os.path.join(base, setting, "crops",
                                    f"4K_{setting}_{num}_{lid}.png")
                r = analyze_crop(path, lid, mmpp)
                if r is None:
                    print(f"{setting}/{num}/{lid}: ESF GAGAL", flush=True)
                    continue
                r["setting"] = setting
                r["photo_number"] = int(num)
                r["orientation"] = int(orient)
                rows.append(r)
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(base, "esf_terang.csv"), index=False)
    print(f"ESF baris: {len(E)}")
    print()
    agg = E.groupby("setting").agg(
        bright=("bright", "mean"), dark=("dark", "mean"),
        sat_frac=("sat_frac", "mean"), otsu_thr=("otsu_thr", "mean"),
        shift_esf50_px=("shift_esf50_px", "mean"),
        shift_esf50_mm=("shift_esf50_mm", "mean"),
        shift_otsu_px=("shift_otsu_px", "mean"),
        width_10_90_px=("width_10_90_px", "mean"))
    print(agg.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("=== geser ESF-50% per lubang (px) ===")
    print(E.pivot_table(index="hole", columns="setting",
                        values="shift_esf50_px", aggfunc="mean")
          .to_string(float_format=lambda x: f"{x:+.2f}"))
    print()
    print("=== terang plateau per lubang ===")
    print(E.pivot_table(index="hole", columns="setting",
                        values="bright", aggfunc="mean")
          .to_string(float_format=lambda x: f"{x:.0f}"))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# MODE SATU FOTO (baru): ukur satu foto WA/raw, per lubang, tanpa folder kerja.
# Cara pakai:  python ukur_satu_foto.py <path_foto>
#   contoh:    python ukur_satu_foto.py 2.png
#              python ukur_satu_foto.py "C:/foto/18v_-4E.png"
# Foto boleh 4K (3840x2160) atau hasil WA (2560x1440 / 1600x900):
# mm/px dikoreksi otomatis dari lebar foto (kalib w_plat 4K = 0.11592 mm/px).
# Output: tabel per lubang (terukur, GT VMS, selisih, lolos) + ringkasan.
# Kode ukur (MIC_PY), deteksi, dan pattern-match SAMA PERSIS dengan pipeline
# tes terang (fungsi-fungsi di atas, tidak diubah).
# ---------------------------------------------------------------------------
MMPP_W_PLAT_4K = 0.11591877043247223  # kalib dengan plat, 10L, 4K
MMPP_BOTTOM_4K = 0.11607089638710022  # kalib bawah, 10L, 4K


def measure_one_photo(path, mm_px=None):
    """Ukur satu foto. mm_px: override mm/px w_plat acuan lebar 4K
    (mis. 0.08162 untuk 4L, dari calib.py); bila None, pakai kalib 10L
    0.11592 yang dikoreksi dari lebar foto."""
    img = cv2.imread(path)
    if img is None:
        print(f"GAGAL baca foto: {path}")
        return
    h, w = img.shape[:2]
    scale = w / 3840.0
    mmpp = (mm_px if mm_px is not None else MMPP_W_PLAT_4K) / scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"foto {w}x{h}  gray mean {gray.mean():.1f}  "
          f"mm/px w_plat {mmpp:.5f} (skala {scale:.4f} dari 4K)"
          + ("  (override --mm-px)" if mm_px is not None else ""))
    ref_centers = [(REF_CENTERS[l][0] * scale, REF_CENTERS[l][1] * scale)
                   for l in LIDS]
    attempts = []
    holes, det_info = detect_holes_dark(img)
    attempts.append(("dark", len(holes)))
    if len(holes) < 11:
        holes = detect_holes_full_frame(img)
        attempts.append(("fullframe", len(holes)))
    if len(holes) < 11:
        det = detect_plate_and_holes(img)
        holes = det.get("holes", [])
        attempts.append(("plate_roi", len(holes)))
    print("deteksi:", attempts)
    if len(holes) < 11:
        print(f"GAGAL deteksi 11/11 lubang (dapat {len(holes)})")
        return
    live = [tuple(h["center"]) for h in holes]
    pat = match_hole_pattern(ref_centers, live)
    print("pattern-match:", pat)
    if pat is None or pat["inliers"] != 11:
        print("GAGAL pattern-match 11/11")
        return
    rank_live = [LIDS[i] for i in sorted(
        range(11), key=lambda i: -holes[pat["mapping"][i]]["radius"])]
    rank_gt = [LIDS[i] for i in sorted(range(11), key=lambda i: -GT_VMS[LIDS[i]])]
    if rank_live != rank_gt:
        print(f"GAGAL cross-check urutan diameter live={rank_live} gt={rank_gt}")
        return
    src = np.array(ref_centers, dtype=np.float64)
    dst = np.array([live[pat["mapping"][i]] for i in range(11)],
                   dtype=np.float64)
    A = np.column_stack([src, np.ones(11)])
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
    M = coef[:2, :].T
    ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    orient = snap90(ang)
    det = np.linalg.det(M)
    print(f"orientasi={orient} deg (sudut affine {ang:.2f}) det={det:.3f} "
          f"(+1 sisi A, -1 sisi B/cermin)")
    crop_dir = os.path.join(os.getcwd(), "crops")
    os.makedirs(crop_dir, exist_ok=True)
    print(f"{'lubang':>6} {'d_px':>7} {'terukur_mm':>10} {'GT_mm':>7} "
          f"{'selisih_mm':>10}  lolos")
    biases, passes = [], []
    for i, lid in enumerate(LIDS):
        h = holes[pat["mapping"][i]]
        cx, cy = h["center"]
        d_px = 2.0 * h["radius"]
        side = int(round(CROP_FACTOR * d_px))
        x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(gray.shape[1], x0 + side), min(gray.shape[0], y0 + side)
        crop = gray[y0c:y1c, x0c:x1c]
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(crop_dir, f"{stem}_{lid}.png"), crop)
        res = measure_hole_mic(crop, scale=1.0)
        gt = GT_VMS[lid]
        t = tol(gt)
        if "diameter_px" in res and math.isfinite(res["diameter_px"]):
            dpx = float(res["diameter_px"])
            dmm = dpx * mmpp
            bias = dmm - gt
            ok = abs(bias) <= t
            biases.append(bias); passes.append(1 if ok else 0)
            print(f"{lid:>6} {dpx:7.2f} {dmm:10.4f} {gt:7.3f} "
                  f"{bias:+10.4f}  {'YA' if ok else 'tidak'}")
        else:
            print(f"{lid:>6} MIC GAGAL res={res}")
    b = np.array(biases)
    print(f"\nRINGKASAN {os.path.basename(path)}: bias {b.mean():+.4f} mm | "
          f"lolos {sum(passes)}/11 | MaxAE {np.abs(b).max():.4f} mm")
    print(f"crop tersimpan di: {crop_dir}")
    return int(sum(passes)), float(b.mean())


def main():
    ap = argparse.ArgumentParser(
        description="Ukur SATU foto plat (WA/raw) dengan pipeline tes terang.")
    ap.add_argument("photo", help="path foto (png/jpg, 4K atau hasil WA)")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    ap.add_argument("--mm-px", type=float, default=None,
                    help="mm/px kalibrasi w_plat (acuan lebar 4K) untuk "
                         "foto ini, mis. 0.08162 untuk 4L (dari calib.py); "
                         "default: otomatis dari lebar gambar dengan "
                         "kalib 10L 0.11592")
    args = ap.parse_args()
    hasil = measure_one_photo(args.photo, args.mm_px)
    if args.alarm and send_alarm is not None:
        if hasil is not None:
            _lolos, _bias = hasil
            send_alarm("Ukur foto selesai",
                       "%s: lolos %d/11 | bias %+.4f mm"
                       % (os.path.basename(args.photo), _lolos, _bias))
        else:
            send_alarm("Ukur foto selesai",
                       "%s: selesai (deteksi gagal)" % os.path.basename(args.photo))


if __name__ == "__main__":
    main()
