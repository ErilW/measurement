#!/usr/bin/env python3
# ATURAN MENGIKAT (Eril, 5 Des 2026, "mati la"):
# GT VMS HANYA untuk scoring — menghitung error, MAE, bias, SD, MaxAE,
# pass rate SETELAH pengukuran selesai. GT TIDAK BOLEH memengaruhi
# penerimaan foto, identifikasi lubang, penghentian sweep, pemilihan
# subset, atau variabel prediktor apa pun. Tidak ada scale2, scale3,
# atau koreksi yang difit ke GT dengan nama apa pun. Karena aturan ini,
# pemilihan subset di script ini HANYA memakai kolom sharpness (bebas-GT)
# dari sweep_log.csv, dan cross-check urutan diameter lawan GT yang dulu
# menolak foto sudah DIHAPUS (identifikasi lubang hanya pattern-match
# geometri, tanpa GT).
"""Jalankan EDSR x4 (saja) pada SUBSET foto sweep, lalu ukur crop lubang
hasil upscale dengan varian fitting MIC/MCC/LS/AREA — untuk rig pengukuran
skripsi Eril (laptop Windows).

Alasan ada script terpisah ini: EDSR penuh itu BERAT, jadi hanya jalan pada
sedikit foto, SETELAH sweep selesai — tidak pernah memblokir sweep_capture.py.

Jalur EDSR utama (UI skripsi): edsr_script.py dijalankan sebagai subprocess,
tanpa argumen, hanya lewat env var:
    SR_WORK_DIR  = folder kerja (script membuat output/ di dalamnya)
    SR_INPUT_DIR = folder berisi crop PNG input
Hasil upscale 4x muncul di SR_WORK_DIR/output/ dengan nama file yang sama.
Jalur ini EDSR resmi penuh (32 blok, 256 fitur) dari repo SNU EDSR-PyTorch.

Jalur cadangan bila UI gagal: EDSR baseline skripsi-clean
(src/sr.py `upscale(bgr, "EDSR", 4, tier="baseline")`, bobot HF asrimanth).
Jalur yang dipakai dicatat per foto di kolom edsr_path (ui/fallback/failed).

Aturan pengukuran (mengikat):
  - GT penilaian HANYA GT VMS (SmartScope PT XYZ), dan HANYA untuk
    scoring SETELAH pengukuran selesai (error/MAE/bias/SD/MaxAE/lolos).
    GT TIDAK PERNAH dipakai untuk memilih foto, menerima/menolak foto,
    mengidentifikasi lubang, atau mengoreksi hasil (lihat komentar
    ATURAN MENGIKAT di atas file).
  - Toleransi: GT < 5 mm -> +-0,05; 5-10 mm -> +-0,1; GT > 10 mm -> +-0,2.
  - mm/px w_plat 4K = 0.11591877043247223, di-scale otomatis dari lebar foto.
  - MIC skala 4: blur 21, close 21, min-area 480 (scale_params.py).
  - d_mm gambar upscale = d_px * (mmpp / 4); RAW = d_px * mmpp.
  - Varian fitting: RAW, Bicubic, dan EDSR diukur dengan varian fitting
    yang SAMA — MIC, MCC, LS (Kasa), AREA — dari mask Otsu yang sama
    (paritas penuh; kolom method di CSV = "<sumber>-<fit>", mis. EDSR-MCC).

Pemilihan subset (default sharpest-per-exposure): baca sweep_log.csv,
kelompokkan per (resolusi, exposure), ambil foto TERTAJAM per exposure
PER RESOLUSI (kolom sharpness sweep_log.csv — metrik bebas-GT,
Laplacian variance), DITAMBAH foto tengah per resolusi (exposure paling
dekat -6; seri: sharpness tertinggi, TIDAK PERNAH lolos/bias). Tanpa
sweep log: fallback N foto pertama di folder foto.
Resolusi sumber (4K/2K/1080/720): tag di nama file "{n}_{RES}_f..." atau
kolom `resolution` di sweep_log.csv; file/log tanpa tag/kolom = 4K.
Brightness sumber (PWM 0-255, sweep v2): kolom `brightness` di
sweep_log.csv atau tag _b{pwm} di nama file; tanpa keduanya = kosong
(foto v1, lampu 24V penuh). Brightness diteruskan ke CSV output
(kolom brightness) supaya EDSR bisa dibandingkan per level PWM.
--limit adalah TOTAL di semua resolusi (bukan per resolusi); kandidat
per resolusi di-interleave round-robin lalu dipotong di limit, supaya
tiap resolusi kebagian jatah. --resolutions membatasi resolusi yang
dipilih (mis. "2K,720"); default = semua resolusi yang ada di log.
EDSR crop di-upscale 4x apa pun resolusi sumbernya; resolusi sumber
dicatat per baris di CSV (kolom resolution). mm/px dihitung dari lebar
foto aktual, jadi berlaku untuk semua resolusi.

Semua output di bawah --output-dir; foto input TIDAK PERNAH ditulis/dihapus.
Setiap foto dan setiap crop dibungkus try/except: gagal -> catat, lanjut.

Cara pakai (di laptop Windows, dari folder eda_sweep):
  python run_edsr_subset.py        # MODE ALL-IN: subset default dari folder
                                   # foto default + sweep log terbaru (lihat --help)
  python run_edsr_subset.py D:/captures --sweep-log D:/logs/sweep_log.csv
  python run_edsr_subset.py D:/captures --rule first-n --limit 3
  python run_edsr_subset.py D:/captures --resolutions 2K,720 --limit 8
  python run_edsr_subset.py D:/captures --skip-edsr   # tes tanpa torch

Butuh: python3, opencv-python (cv2), numpy. Torch hanya bila EDSR jalan.
"""
import argparse
import csv
import glob
import itertools
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# KONFIG (mengikat — jangan diubah tanpa perintah Eril)
# ---------------------------------------------------------------------------
LIDS = [f"L{i:02d}" for i in range(1, 12)]
GT_VMS = {"L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
          "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
          "L09": 5.163, "L10": 8.157, "L11": 12.089}
CROP_FACTOR = 3.1
SR_SCALE = 4
MMPP_W_PLAT_4K = 0.11591877043247223  # kalib dengan plat, 10L, 4K
# Posisi lubang acuan di foto 4K 001110 (plat_001110_anotasi_GT_baru.json).
REF_CENTERS = {"L01": (2117, 602), "L02": (1461, 617), "L03": (1736, 710),
               "L04": (1967, 755), "L05": (1704, 902), "L06": (2175, 958),
               "L07": (1473, 991), "L08": (1907, 1043), "L09": (1688, 1300),
               "L10": (1439, 1324), "L11": (2137, 1339)}
CSV_COLUMNS = ["photo_file", "resolution", "exposure", "focus", "saturation", "contrast",
               "brightness",
               "hole_id", "gt_mm", "method", "d_mm", "err_mm", "pass",
               "edsr_path", "seconds"]
IMG_EXTS = (".png", ".jpg", ".jpeg")

# Folder foto default mode ALL-IN (dicoba berurutan; yang pertama ada dan
# bisa dibaca yang dipakai). Bisa di-override dengan argumen photo_dir.
DEFAULT_PHOTO_DIRS = ["D:/captures",
                      "C:/Users/NPC/Documents/skripsi/captures/new_test",
                      "./captures"]

# Pola auto-discovery sweep_log.csv (dicoba berurutan; untuk pola time_*
# dipilih file dengan mtime terbaru).
SWEEP_LOG_GLOBS = ["D:/logs/time_*/sweep_log.csv",
                   "C:/Users/NPC/Documents/skripsi/captures/new_test_logs"
                   "/time_*/sweep_log.csv"]


def resolve_default_photo_dir():
    """Cari folder foto default pertama yang ada dan bisa dibaca.

    Kembalikan path-nya, atau None bila tidak satu pun ada."""
    for cand in DEFAULT_PHOTO_DIRS:
        if os.path.isdir(cand) and os.access(cand, os.R_OK):
            return cand
    return None


def find_sweep_log():
    """Auto-discovery sweep_log.csv bila --sweep-log tidak diberikan.

    Urutan: (1) ./sweep_log.csv di cwd; (2) D:/logs/time_*/sweep_log.csv
    (terbaru menurut mtime); (3) .../new_test_logs/time_*/sweep_log.csv
    (terbaru menurut mtime). Kembalikan path-nya, atau None bila tidak
    satu pun ketemu (pemanggil fallback ke first-n dan mencatatnya)."""
    cand = os.path.join(os.getcwd(), "sweep_log.csv")
    if os.path.isfile(cand):
        return cand
    for pattern in SWEEP_LOG_GLOBS:
        matches = [p for p in glob.glob(pattern) if os.path.isfile(p)]
        if matches:
            return max(matches, key=os.path.getmtime)
    return None


ALL_IN_EPILOG = """MODE ALL-IN (tanpa argumen):
  Jalankan script ini tanpa argumen sama sekali, maka script jalan FULL
  dengan nilai default — tidak perlu setting satu-satu dulu:

    python run_edsr_subset.py

  Yang dijalanin di mode all-in:
    - Subset foto default dari folder foto default (lihat daftar di bawah),
      aturan sharpest-per-exposure PER RESOLUSI: foto tertajam per
      exposure di tiap resolusi (kolom sharpness sweep_log.csv, metrik
      bebas-GT) DITAMBAH foto tengah per resolusi (exposure paling dekat
      -6; seri: sharpness tertinggi, TIDAK PERNAH lolos/bias), maksimal
      12 foto TOTAL di semua resolusi (limit default; --resolutions
      membatasi resolusi yang dipilih, mis. --resolutions 2K,720).
    - Sweep log dicari otomatis bila --sweep-log tidak diberikan:
      (1) ./sweep_log.csv di cwd, (2) D:/logs/time_*/sweep_log.csv
      (terbaru), (3) .../new_test_logs/time_*/sweep_log.csv (terbaru).
      Bila tidak ketemu, fallback ke foto pertama (first-n) dan dicatat
      di log.
    - EDSR x4 (saja) per crop lubang via jalur UI (edsr_script.py) dengan
      fallback ke EDSR baseline skripsi-clean bila UI gagal; upscale
      tetap 4x apa pun resolusi sumber (4K/2K/1080/720); lalu ukur
      RAW + Bicubic + EDSR dengan varian fitting MIC/MCC/LS/AREA
      (paritas penuh; GT VMS hanya untuk scoring). Resolusi sumber
      dicatat per baris di edsr_measurements.csv (kolom resolution).
    - Output: edsr_measurements.csv + edsr_run_log.txt di folder output
      (default: <folder foto>/../edsr_subset). Bila kedua jalur EDSR
      (ui dan fallback) terpakai dalam satu run, keduanya dilaporkan
      terpisah per edsr_path di log — jangan digabung dalam satu
      perbandingan.
  Folder foto default dicoba berurutan (yang pertama ada dipakai):
    1. D:/captures
    2. C:/Users/NPC/Documents/skripsi/captures/new_test
    3. ./captures
  Bila tidak satu pun folder di atas ada, script berhenti dengan pesan
  jelas (bukan traceback) — beri folder foto sebagai argumen.
  Semua nilai default di atas tetap bisa di-override: beri folder foto
  sebagai argumen, atau pakai --sweep-log / --rule / --limit /
  --resolutions / --output-dir / --skip-edsr.
"""


def tol(gt):
    """Toleransi lolos (mm) dari GT VMS."""
    return 0.05 if gt < 5 else (0.1 if gt <= 10 else 0.2)


def snap90(deg):
    return int(round(deg / 90.0) * 90) % 360


# ---------------------------------------------------------------------------
# scale_params.py (skripsi-clean/src) — disalin agar script berdiri sendiri.
# Parameter MIC yang di-scale dengan faktor upscale gambar.
# scale=1.0 -> (blur 5, close 5, min-area 30); scale=4 -> (21, 21, 480).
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
    """Parameter MIC untuk satu skala gambar."""
    s = float(scale)
    return {"blur_k": odd_kernel(5, s), "close_k": odd_kernel(5, s),
            "min_area": scaled_area(30, s)}


# ---------------------------------------------------------------------------
# mic.py (skripsi-clean/src) — disalin agar script berdiri sendiri.
# MIC = lingkaran terbesar yang muat di dalam siluet lubang (pin terbesar
# yang lolos). Distance transform HARUS DIST_MASK_PRECISE (Euclidean eksak);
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
    """Ukur diameter MIC satu lubang. Kembalikan dict diameter_px, dll.,
    atau {"error": ...} bila gagal. Diameter dikembalikan dalam px domain
    gambar ini; pemanggil mengonversi: d_mm = d_px / scale * mm_per_px."""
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
# Varian fitting — disalin dari measure_eda.py (fit_mcc, fit_ls, fit_area,
# largest_contour, contour_points). Semua varian bekerja dari SATU mask
# Otsu yang sama (segment_hole_mask di atas) + kontur terluasnya, jadi
# RAW, Bicubic, dan EDSR bisa dibandingkan dengan varian yang sama
# (paritas penuh). Tepi yang dipakai di sini HANYA Otsu; Canny/Zernike
# tidak dipakai di script ini (bukan keterbatasan EDSR, tapi cakupan
# script subset ini — dicatat di log run).
#   MIC  = maximum inscribed circle (diameter = 2 * radius MIC).
#   MCC  = minimum circumscribed circle (minEnclosingCircle titik tepi).
#   LS   = least squares aljabar / Kasa (x^2+y^2+Dx+Ey+F=0).
#   AREA = diameter dari luas piksel mask (2*sqrt(area/pi)).
# ---------------------------------------------------------------------------
def largest_contour(mask):
    """Kontur terluas dari sebuah mask; None bila tidak ada."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def contour_points(contour):
    """Kontur OpenCV -> array titik (N, 2) float32 untuk MCC/LS."""
    if contour is None:
        return None
    return np.asarray(contour, dtype=np.float32).reshape(-1, 2)


def fit_mic(mask):
    """MIC: maximum_inscribed_circle(mask) -> diameter_px = 2*radius."""
    res = maximum_inscribed_circle(mask)
    if res is None:
        return None
    return 2.0 * float(res[2])


def fit_mcc(points):
    """MCC: lingkaran terkecil yang melingkupi semua titik tepi."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    (_cx, _cy), radius = cv2.minEnclosingCircle(pts)
    if not np.isfinite(radius) or radius <= 0:
        return None
    return 2.0 * float(radius)


def fit_ls(points):
    """LS (Kasa): least squares aljabar x^2+y^2+Dx+Ey+F=0 pada titik tepi."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    b = -(x ** 2 + y ** 2)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    d, e, f = (float(v) for v in sol)
    r2 = (d * d + e * e) / 4.0 - f
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return 2.0 * float(math.sqrt(r2))


def fit_area(mask):
    """AREA: diameter dari luas piksel mask (2*sqrt(area/pi))."""
    if mask is None:
        return None
    area = float(cv2.countNonZero(mask))
    if not np.isfinite(area) or area <= 0:
        return None
    return 2.0 * float(math.sqrt(area / math.pi))


FITS = ["MIC", "MCC", "LS", "AREA"]


def measure_hole_fits(gray_crop, scale=1.0):
    """Semua varian fitting (MIC, MCC, LS/Kasa, AREA) dari satu crop,
    memakai SATU mask Otsu yang sama. Kembalikan dict {fit: diameter_px
    atau None}. Kernel MIC di-scale dengan `scale` (skala 4 -> 21/21/480),
    sama seperti measure_hole_mic."""
    gray = (cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
            if gray_crop.ndim == 3 else gray_crop)
    mask = segment_hole_mask(gray, scale=scale)
    if mask is None:
        return {fit: None for fit in FITS}
    contour = largest_contour(mask)
    pts = contour_points(contour)
    out = {}
    try:
        out["MIC"] = fit_mic(mask)
    except Exception:  # noqa: BLE001 — satu fit gagal tidak menggagalkan yang lain
        out["MIC"] = None
    try:
        out["MCC"] = fit_mcc(pts) if pts is not None else None
    except Exception:  # noqa: BLE001
        out["MCC"] = None
    try:
        out["LS"] = fit_ls(pts) if pts is not None else None
    except Exception:  # noqa: BLE001
        out["LS"] = None
    try:
        out["AREA"] = fit_area(mask)
    except Exception:  # noqa: BLE001
        out["AREA"] = None
    return out


# ---------------------------------------------------------------------------
# Deteksi plat + lubang — disalin dari tes_terang_10l/ukur_satu_foto.py
# (plate_detection.py skripsi_audit + detect_holes_dark measure_terang.py).
# Urutan percobaan: dark-hierarchy -> full-frame -> plate-ROI.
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
    """Deteksi blob lubang terang di seluruh frame (tanpa mask plat)."""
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


def detect_holes_dark(img):
    """Deteksi lubang foto GELAP (mis. 16v). find_plate_roi normal gagal
    karena backlight redup: plat gelap tidak terpisah dari meja gelap.
    Cara: Otsu -> kontur terang terbesar = backlight -> anak gelap terbesar
    di dalamnya = plat -> deteksi lubang di dalam mask plat."""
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


def match_hole_pattern(ref_centers, live_centers, ratio_tol=0.05):
    """Cocokkan dua pola pusat lubang tanpa poligon plat (affine dari segitiga
    acuan, lalu verifikasi jumlah inlier). Kembalikan
    {"mapping": {ref_idx: live_idx}, "inliers": int, "ambiguous": bool}
    atau None."""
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
# Pemilihan subset
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Resolusi sumber — tag di nama file "{n}_{RES}_f..." atau kolom `resolution`
# di sweep_log.csv. File/log tanpa tag/kolom = 4K (sweep 4K lama). Tag
# dikenali case-insensitive ("2k" -> "2K"); nilai lain ditolak --resolutions.
# ---------------------------------------------------------------------------
RESOLUTIONS = ["4K", "2K", "1080", "720"]
_FNAME_RES_RE = re.compile(r"^\d+_(4K|2K|1080|720)_", re.IGNORECASE)


def normalize_resolution(value):
    """Normalisasi tag resolusi ke bentuk kanonik ("2k" -> "2K").

    Kembalikan "4K"/"2K"/"1080"/"720", atau None bila tidak dikenali."""
    if value is None:
        return None
    text = str(value).strip().upper()
    return text if text in RESOLUTIONS else None


def brightness_from_filename(fname):
    """PWM lampu dari tag _b{pwm} di nama file v2
    ("{n}_{RES}_f..._e-6_b128_r1.png" -> 128); tanpa tag = None
    (foto v1, lampu 24V penuh tanpa kontrol PWM)."""
    m = re.search(r"_b(\d+)_", os.path.basename(fname or ""))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    m = re.search(r"_b(\d+)\.", os.path.basename(fname or ""))
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def resolution_from_filename(fname):
    """Tag resolusi dari nama file "{n}_{RES}_f..."; tanpa tag = "4K"."""
    m = _FNAME_RES_RE.match(os.path.basename(fname or ""))
    return normalize_resolution(m.group(1)) if m else "4K"


def parse_resolutions_arg(value):
    """Uraikan --resolutions ("2K,720,1080" / "2K", case-insensitive).

    Kembalikan list kanonik urut RESOLUTIONS, atau None bila value kosong.
    Raise ValueError bila ada tag yang tidak dikenal."""
    if value is None or str(value).strip() == "":
        return None
    wanted, unknown = [], []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        norm = normalize_resolution(part)
        if norm is None:
            unknown.append(part)
        elif norm not in wanted:
            wanted.append(norm)
    if unknown:
        raise ValueError("resolusi tidak dikenal: %s (pilihan: %s)"
                         % (", ".join(unknown), ", ".join(RESOLUTIONS)))
    if not wanted:
        return None
    return [r for r in RESOLUTIONS if r in wanted]


def _pick_col(fieldnames, *names):
    """Cari nama kolom pertama yang ada (toleran terhadap variasi nama)."""
    lower = { (f or "").strip().lower(): f for f in (fieldnames or []) }
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _to_float(value, default=None):
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def read_sweep_log(path):
    """Baca sweep_log.csv -> list dict per BARIS FOTO (satu baris per foto).

    Kolom yang dicari (nama boleh bervariasi): photo_file, exposure, focus,
    saturation, contrast, sharpness, resolution, brightness. sharpness =
    Laplacian variance dari sweep_capture.py — metrik ketajaman BEBAS-GT;
    kolom lolos/bias TIDAK dibaca di sini (aturan mengikat 5 Des 2026: GT
    tidak boleh memengaruhi pemilihan subset). Bila file tidak ada / tidak
    bisa dibaca / kolom kuncinya hilang -> kembalikan None (pemanggil pakai
    fallback). Kolom sharpness boleh hilang: nilainya jadi 0.0 (pemilihan
    tetap jalan, seri diputus urutan file) dan dicatat di log pemanggil.
    Kolom resolution boleh hilang (log lama): resolusi diambil dari tag
    nama file "{n}_{RES}_f...", file tanpa tag = "4K". Kolom brightness
    boleh hilang (log v1): brightness diambil dari tag _b{pwm} di nama
    file, tanpa tag = None (lampu 24V penuh).
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return None
            col_photo = _pick_col(reader.fieldnames,
                                  "photo_file", "photo", "file", "path",
                                  "photo_path")
            col_exp = _pick_col(reader.fieldnames, "exposure", "exp")
            col_focus = _pick_col(reader.fieldnames, "focus")
            col_sat = _pick_col(reader.fieldnames, "saturation", "sat")
            col_con = _pick_col(reader.fieldnames, "contrast", "con")
            col_sharp = _pick_col(reader.fieldnames, "sharpness", "sharp")
            col_res = _pick_col(reader.fieldnames, "resolution")
            col_bri = _pick_col(reader.fieldnames, "brightness", "pwm")
            if col_photo is None or col_exp is None:
                return None
            rows = []
            for row in reader:
                photo = (row.get(col_photo) or "").strip()
                if not photo:
                    continue
                exp = _to_float(row.get(col_exp))
                if exp is None:
                    continue
                # Resolusi: kolom `resolution` dulu; bila kolom tidak ada
                # (log lama) atau nilainya tidak dikenal, pakai tag nama
                # file; file tanpa tag = 4K.
                res = normalize_resolution(row.get(col_res)) if col_res else None
                if res is None:
                    res = resolution_from_filename(photo)
                # Brightness: kolom `brightness` dulu; bila kolom tidak
                # ada (log v1) atau kosong, pakai tag _b{pwm} di nama
                # file; tanpa tag = None (lampu 24V penuh).
                bri = _to_float(row.get(col_bri)) if col_bri else None
                if bri is None:
                    bri = brightness_from_filename(photo)
                elif float(bri).is_integer():
                    bri = int(bri)
                rows.append({
                    "photo_file": os.path.basename(photo),
                    "resolution": res,
                    "brightness": bri,
                    "exposure": exp,
                    "focus": _to_float(row.get(col_focus)) if col_focus else None,
                    "saturation": _to_float(row.get(col_sat)) if col_sat else None,
                    "contrast": _to_float(row.get(col_con)) if col_con else None,
                    "sharpness": _to_float(row.get(col_sharp), 0.0) if col_sharp else 0.0,
                    "has_sharpness": bool(col_sharp),
                    "has_resolution": bool(col_res),
                })
            return rows if rows else None
    except Exception:
        return None


def select_subset(photo_dir, sweep_log_path, rule, limit, resolutions=None):
    """Pilih subset foto yang menjangkau SEMUA resolusi. Kembalikan
    (daftar dict foto, catatan log).

    Setiap dict: {"path", "resolution", "brightness", "exposure", "focus",
    "saturation", "contrast", "source"} — source = "sweep-log" atau
    "first-n-fallback". brightness = PWM lampu (int 0-255) atau None
    (foto v1 / tanpa tag _b). `resolutions` = list tag kanonik yang diminta
    (--resolutions) atau None (= semua resolusi yang ada di log / folder).
    `limit` adalah TOTAL di semua resolusi (bukan per resolusi): kandidat
    per resolusi di-interleave round-robin (urut RESOLUTIONS) lalu dipotong
    di limit, supaya tiap resolusi kebagian jatah.
    """
    all_files = sorted(
        os.path.join(photo_dir, f) for f in os.listdir(photo_dir)
        if f.lower().endswith(IMG_EXTS)
        and os.path.isfile(os.path.join(photo_dir, f)))
    if not all_files:
        return [], f"TIDAK ADA foto di {photo_dir}"
    # Resolusi yang ada di folder (dari tag nama file; tanpa tag = 4K).
    present_in_folder = [r for r in RESOLUTIONS
                         if any(resolution_from_filename(f) == r
                                for f in all_files)]

    def _first_n(file_list, source, note_prefix):
        """N foto pertama dari file_list (sudah terfilter resolusi)."""
        picked = [{"path": p,
                   "resolution": resolution_from_filename(os.path.basename(p)),
                   "brightness": brightness_from_filename(os.path.basename(p)),
                   "exposure": None, "focus": None,
                   "saturation": None, "contrast": None,
                   "source": source} for p in file_list[:limit]]
        return picked, f"{note_prefix}: {len(picked)} foto"

    def _in_scope_files(wanted):
        """File di folder yang resolusinya masuk `wanted`."""
        return [p for p in all_files
                if resolution_from_filename(os.path.basename(p)) in wanted]

    if rule == "first-n":
        wanted = resolutions if resolutions else present_in_folder
        in_scope = _in_scope_files(wanted)
        if not in_scope:
            return [], (f"rule=first-n: tidak ada foto resolusi "
                        f"{', '.join(wanted)} di {photo_dir} "
                        f"(yang ada: {', '.join(present_in_folder)})")
        return _first_n(in_scope, "first-n",
                        f"rule=first-n (resolusi {', '.join(wanted)})")

    # sharpest-per-exposure PER RESOLUSI dari sweep log (BEBAS-GT: hanya
    # sharpness). Tanpa log yang bisa dibaca -> fallback first-n, tetap
    # dalam resolusi yang diminta (atau semua yang ada di folder).
    rows = read_sweep_log(sweep_log_path) if sweep_log_path else None
    if rows is None:
        wanted = resolutions if resolutions else present_in_folder
        in_scope = _in_scope_files(wanted)
        if not in_scope:
            return [], ("rule=sharpest-per-exposure: sweep log tidak "
                        "diberikan / tidak bisa dibaca dan tidak ada foto "
                        f"resolusi {', '.join(wanted)} di folder "
                        "-> tidak ada foto dipilih")
        reason = ("sweep log tidak diberikan / tidak bisa dibaca "
                  "(kolom photo_file+exposure wajib) -> fallback first-n")
        return _first_n(in_scope, "first-n-fallback",
                        f"rule=sharpest-per-exposure: {reason}")

    by_name = {os.path.basename(p): p for p in all_files}
    usable = [r for r in rows if r["photo_file"] in by_name]
    if not usable:
        wanted = resolutions if resolutions else present_in_folder
        in_scope = _in_scope_files(wanted)
        if not in_scope:
            return [], ("rule=sharpest-per-exposure: tidak ada baris sweep "
                        "log yang cocok dengan foto di folder dan tidak ada "
                        f"foto resolusi {', '.join(wanted)} -> tidak ada "
                        "foto dipilih")
        return _first_n(
            in_scope, "first-n-fallback",
            "rule=sharpest-per-exposure: tidak ada baris sweep log yang "
            "cocok dengan foto di folder -> fallback first-n")

    # Default (tanpa --resolutions): semua resolusi yang ada di log.
    if resolutions is None:
        wanted = [r for r in RESOLUTIONS
                  if any(u["resolution"] == r for u in usable)]
    else:
        wanted = resolutions
    # Resolusi yang diminta tapi tidak ada di log (dicatat, dilewati).
    missing = [r for r in wanted
               if not any(u["resolution"] == r for u in usable)]
    usable = [r for r in usable if r["resolution"] in wanted]
    if not usable:
        in_scope = _in_scope_files(wanted)
        if not in_scope:
            return [], ("rule=sharpest-per-exposure: resolusi yang diminta "
                        f"({', '.join(wanted)}) tidak ada di sweep log "
                        "maupun di folder -> tidak ada foto dipilih")
        return _first_n(
            in_scope, "first-n-fallback",
            "rule=sharpest-per-exposure: resolusi yang diminta tidak ada "
            "di sweep log -> fallback first-n")

    # Per resolusi: foto tertajam per exposure (sharpness tertinggi —
    # kolom sharpness sweep_log.csv, Laplacian variance, metrik bebas-GT;
    # bila kolom sharpness tidak ada di log, nilainya 0.0 untuk semua
    # baris) DITAMBAH foto tengah per resolusi (exposure paling dekat -6;
    # seri: sharpness tertinggi). TIDAK PERNAH memakai lolos/bias.
    per_res = {}
    centers = {}
    for res in wanted:
        group_res = [r for r in usable if r["resolution"] == res]
        if not group_res:
            continue
        chosen = {}
        by_exp = {}
        for r in group_res:
            by_exp.setdefault(r["exposure"], []).append(r)
        for exp, group in by_exp.items():
            best = sorted(group, key=lambda r: -r["sharpness"])[0]
            chosen[best["photo_file"]] = best
        center = sorted(group_res,
                        key=lambda r: (abs(r["exposure"] - (-6.0)),
                                       -r["sharpness"]))[0]
        chosen[center["photo_file"]] = center
        centers[res] = center
        per_res[res] = sorted(chosen.values(),
                              key=lambda r: (r["exposure"], r["photo_file"]))
    # Interleave round-robin antar resolusi (urut RESOLUTIONS), potong di
    # limit — limit adalah TOTAL di semua resolusi, bukan per resolusi.
    picked_rows = []
    queues = {res: list(per_res.get(res, [])) for res in wanted}
    while len(picked_rows) < limit and any(queues.values()):
        for res in wanted:
            if len(picked_rows) >= limit:
                break
            if queues[res]:
                picked_rows.append(queues[res].pop(0))
    picked = []
    for r in sorted(picked_rows,
                    key=lambda r: (RESOLUTIONS.index(r["resolution"]),
                                   r["exposure"], r["photo_file"])):
        picked.append({"path": by_name[r["photo_file"]],
                       "resolution": r["resolution"],
                       "brightness": r.get("brightness"),
                       "exposure": r["exposure"], "focus": r["focus"],
                       "saturation": r["saturation"],
                       "contrast": r["contrast"], "source": "sweep-log"})
    sharp_note = "" if all(r.get("has_sharpness") for r in usable) else \
        " (PERINGATAN: kolom sharpness tidak ada di sweep log -> sharpness=0)"
    res_note = "" if all(r.get("has_resolution") for r in usable) else \
        " (kolom resolution tidak ada di sweep log -> resolusi dari tag nama file, tanpa tag = 4K)"
    counts = ", ".join(
        f"{res}: {sum(1 for p in picked if p['resolution'] == res)} foto"
        for res in wanted if any(p["resolution"] == res for p in picked))
    center_note = ", ".join(
        f"{res} tengah exp={centers[res]['exposure']:.0f}"
        for res in wanted if res in centers)
    missing_note = (f" (resolusi diminta tapi tidak ada di log: "
                    f"{', '.join(missing)})" if missing else "")
    note = (f"rule=sharpest-per-exposure per resolusi: {counts}; "
            f"foto tengah ({center_note}); dipilih {len(picked)} foto "
            f"(limit {limit} TOTAL di semua resolusi)"
            f"{missing_note}{sharp_note}{res_note}")
    return picked, note


# ---------------------------------------------------------------------------
# EDSR — jalur UI (subprocess) + fallback skripsi-clean (in-process)
# ---------------------------------------------------------------------------
def run_edsr_ui(edsr_script, sr_work_dir, input_dir, timeout):
    """Jalankan edsr_script.py UI sebagai subprocess.

    Script itu tidak pakai argumen CLI: semua lewat env SR_WORK_DIR dan
    SR_INPUT_DIR; hasil di SR_WORK_DIR/output/<nama-file>.png.
    Kembalikan (ok, dict info) — info berisi returncode/waktu/jumlah output.
    """
    os.makedirs(sr_work_dir, exist_ok=True)
    out_dir = os.path.join(sr_work_dir, "output")
    env = dict(os.environ)
    env["SR_WORK_DIR"] = sr_work_dir
    env["SR_INPUT_DIR"] = input_dir
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, edsr_script], env=env, timeout=timeout,
            capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return False, {"error": f"timeout {timeout} dtk",
                       "seconds": round(time.time() - t0, 1)}
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"{type(exc).__name__}: {exc}",
                       "seconds": round(time.time() - t0, 1)}
    seconds = round(time.time() - t0, 1)
    n_out = len([f for f in os.listdir(out_dir)
                 if f.lower().endswith(".png")]) if os.path.isdir(out_dir) else 0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-500:]
        return False, {"error": f"exit {proc.returncode}: {tail}",
                       "seconds": seconds, "n_out": n_out}
    if n_out == 0:
        return False, {"error": "tidak ada file output di output/",
                       "seconds": seconds, "n_out": 0}
    return True, {"returncode": proc.returncode, "seconds": seconds,
                  "n_out": n_out}


def run_edsr_fallback(clean_root, crop_paths, out_dir):
    """EDSR baseline skripsi-clean in-process (satu kali muat model).

    Kembalikan (ok, info). Import dijaga try/except: bila skripsi-clean
    tidak ada / bobot belum diunduh, gagal dengan pesan jelas, bukan crash.
    """
    try:
        if clean_root not in sys.path:
            sys.path.insert(0, clean_root)
        from src import models, sr  # noqa: F401  (impor lokal, dijaga)
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"import skripsi-clean gagal: {exc}"}
    try:
        net, dev = models.load_model("EDSR", "baseline", 4)
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"muat bobot EDSR baseline gagal: {exc}"}
    os.makedirs(out_dir, exist_ok=True)
    n_ok, errors = 0, []
    for src_path in crop_paths:
        try:
            bgr = cv2.imread(src_path)
            if bgr is None:
                raise ValueError("crop tidak bisa dibaca")
            out = sr.upscale(bgr, "EDSR", 4, tier="baseline", net=net, dev=dev)
            cv2.imwrite(os.path.join(out_dir, os.path.basename(src_path)), out)
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{os.path.basename(src_path)}: {exc}")
    if n_ok == 0:
        return False, {"error": "fallback: semua crop gagal: " + "; ".join(errors)}
    return True, {"n_ok": n_ok, "errors": errors}


# ---------------------------------------------------------------------------
# Per foto: deteksi -> crop -> EDSR -> Bicubic -> MIC -> tulis CSV
# ---------------------------------------------------------------------------
def detect_and_match(img):
    """Deteksi 11 lubang + pattern-match ke REF_CENTERS (di-scale ke lebar
    foto). Identifikasi lubang HANYA pattern-match geometri, TANPA GT
    (aturan mengikat 5 Des 2026: cross-check urutan diameter lawan GT
    yang dulu menolak foto sudah dihapus).
    Kembalikan (holes_terurut_L01..L11, orientasi_deg, info) atau raise."""
    h, w = img.shape[:2]
    scale = w / 3840.0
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
    if len(holes) < 11:
        raise RuntimeError(f"deteksi hanya {len(holes)}/11 lubang "
                           f"(percobaan: {attempts}; dark: {det_info})")
    live = [tuple(hh["center"]) for hh in holes]
    pat = match_hole_pattern(ref_centers, live)
    if pat is None or pat["inliers"] != 11:
        raise RuntimeError(f"pattern-match gagal: {pat}")
    src = np.array(ref_centers, dtype=np.float64)
    dst = np.array([live[pat["mapping"][i]] for i in range(11)],
                   dtype=np.float64)
    A = np.column_stack([src, np.ones(11)])
    coef, *_ = np.linalg.lstsq(A, dst, rcond=None)
    M = coef[:2, :].T
    ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    orient = snap90(ang)
    ordered = [holes[pat["mapping"][i]] for i in range(11)]
    info = (f"deteksi {attempts} orient={orient} "
            f"(sudut affine {ang:.2f})")
    return ordered, orient, info


def extract_crops(gray, holes, crop_dir):
    """Potong 11 crop lubang (gray, sisi = 3.1 * d_px di sekitar pusat live).
    Kembalikan {hole_id: path_crop}. Crop yang terpotong tepi foto dilewati
    (dicatat pemanggil lewat KeyError — di sini crop tetap ditulis apa adanya
    bila ukurannya > 0; MIC yang akan gagal bila siluet tidak lengkap)."""
    os.makedirs(crop_dir, exist_ok=True)
    paths = {}
    for lid, hole in zip(LIDS, holes):
        cx, cy = hole["center"]
        d_px = 2.0 * hole["radius"]
        side = int(round(CROP_FACTOR * d_px))
        x0 = int(round(cx - side / 2))
        y0 = int(round(cy - side / 2))
        x0c, y0c = max(0, x0), max(0, y0)
        x1c = min(gray.shape[1], x0 + side)
        y1c = min(gray.shape[0], y0 + side)
        crop = gray[y0c:y1c, x0c:x1c]
        if crop.size == 0:
            continue
        name = f"{lid}.png"
        cv2.imwrite(os.path.join(crop_dir, name), crop)
        paths[lid] = os.path.join(crop_dir, name)
    return paths


def _measure_row(photo_file, meta, lid, method, d_px, mmpp_eff, edsr_path,
                 seconds):
    """Satu baris CSV dari diameter px terukur (atau None bila MIC gagal)."""
    gt = GT_VMS[lid]
    bri = meta.get("brightness")
    bri = "" if bri is None else bri
    if d_px is None or not math.isfinite(d_px):
        return {"photo_file": photo_file, "resolution": meta.get("resolution") or "4K",
                "exposure": meta["exposure"],
                "focus": meta["focus"], "saturation": meta["saturation"],
                "contrast": meta["contrast"], "brightness": bri, "hole_id": lid, "gt_mm": gt,
                "method": method, "d_mm": "", "err_mm": "", "pass": 0,
                "edsr_path": edsr_path, "seconds": seconds}
    d_mm = float(d_px) * mmpp_eff
    err = d_mm - gt
    return {"photo_file": photo_file, "resolution": meta.get("resolution") or "4K",
            "exposure": meta["exposure"],
            "focus": meta["focus"], "saturation": meta["saturation"],
            "contrast": meta["contrast"], "brightness": bri, "hole_id": lid, "gt_mm": gt,
            "method": method, "d_mm": f"{d_mm:.4f}", "err_mm": f"{err:+.4f}",
            "pass": 1 if abs(err) <= tol(gt) else 0,
            "edsr_path": edsr_path, "seconds": seconds}


def _fits_for_image(gray_img, scale, lid, source, log_lines):
    """Semua varian fitting satu gambar crop (try/except per crop).
    Kembalikan dict {fit: diameter_px} atau None bila gagal total."""
    try:
        fits = measure_hole_fits(gray_img, scale=scale)
        if all(v is None for v in fits.values()):
            log_lines.append(f"  {lid} {source}: semua fitting gagal "
                             f"(mask tidak ketemu)")
        return fits
    except Exception as exc:  # noqa: BLE001
        log_lines.append(f"  {lid} {source} exception: {exc}")
        return None


def _write_fit_rows(csv_writer, photo_file, meta, lid, source, fits,
                    mmpp_eff, edsr_path, seconds):
    """Tulis satu baris CSV per varian fitting (MIC/MCC/LS/AREA) untuk satu
    sumber gambar (RAW/BICUBIC/EDSR). fits=None -> semua baris kosong.
    Kembalikan jumlah baris yang ditulis."""
    n = 0
    for fit in FITS:
        dpx = fits.get(fit) if fits else None
        csv_writer.writerow(_measure_row(
            photo_file, meta, lid, f"{source}-{fit}", dpx, mmpp_eff,
            edsr_path, seconds))
        n += 1
    return n


def process_photo(photo_meta, args, csv_writer, log_lines):
    """Satu foto penuh: deteksi -> crop -> EDSR -> Bicubic -> MIC -> CSV.
    Semua kegagalan dicatat di log dan mengembalikan (False, edsr_path);
    tidak pernah melempar ke pemanggil (batch terus jalan)."""
    path = photo_meta["path"]
    photo_file = os.path.basename(path)
    stem = os.path.splitext(photo_file)[0]
    t_photo = time.time()
    edsr_path = "not-run"
    log_lines.append(f"--- {photo_file} (resolusi "
                     f"{photo_meta.get('resolution') or '4K'}) ---")
    try:
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError("foto tidak bisa dibaca")
        h, w = img.shape[:2]
        mmpp = MMPP_W_PLAT_4K / (w / 3840.0)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        holes, orient, det_info = detect_and_match(img)
        log_lines.append(f"  deteksi OK: {det_info}")

        # 1) Crop 11 lubang ke folder temp (di bawah output-dir, BUKAN di
        #    folder foto).
        crop_dir = os.path.join(args.output_dir, "tmp_crops", stem)
        crop_paths = extract_crops(gray, holes, crop_dir)
        if len(crop_paths) != 11:
            missing = [l for l in LIDS if l not in crop_paths]
            raise RuntimeError(f"crop gagal untuk {missing}")
        log_lines.append(f"  crop: 11 crop di {crop_dir}")

        # 2) EDSR x4 (kecuali --skip-edsr). Crop di-upscale 4x apa pun
        #    resolusi sumbernya (4K/2K/1080/720); mm/px sudah dihitung dari
        #    lebar foto aktual di atas, jadi konversi d_mm tetap benar.
        log_lines.append("  EDSR: upscale 4x (tetap 4x apa pun resolusi "
                         f"sumber {photo_meta.get('resolution') or '4K'})")
        edsr_path = "skipped"
        edsr_out_dir = None
        edsr_seconds = 0.0
        if not args.skip_edsr:
            sr_work = os.path.join(args.output_dir, "sr_work", stem)
            if not os.path.isfile(args.edsr_script):
                log_lines.append(f"  EDSR UI: script tidak ada: "
                                 f"{args.edsr_script} -> fallback")
                ok, info = run_edsr_fallback(
                    args.clean_root,
                    [crop_paths[l] for l in LIDS],
                    os.path.join(sr_work, "output"))
                edsr_path = "fallback" if ok else "failed"
                if ok:
                    edsr_out_dir = os.path.join(sr_work, "output")
                    log_lines.append(f"  EDSR fallback OK: {info}")
                else:
                    log_lines.append(f"  EDSR fallback GAGAL: {info}")
            else:
                ok, info = run_edsr_ui(args.edsr_script, sr_work, crop_dir,
                                       args.timeout)
                edsr_seconds = info.get("seconds", 0.0)
                if ok:
                    edsr_path = "ui"
                    edsr_out_dir = os.path.join(sr_work, "output")
                    log_lines.append(
                        f"  EDSR UI OK: {info['n_out']} output, "
                        f"{info['seconds']} dtk, exit "
                        f"{info.get('returncode')}")
                else:
                    log_lines.append(f"  EDSR UI GAGAL: {info} -> fallback")
                    ok2, info2 = run_edsr_fallback(
                        args.clean_root,
                        [crop_paths[l] for l in LIDS],
                        os.path.join(sr_work, "output"))
                    edsr_path = "fallback" if ok2 else "failed"
                    if ok2:
                        edsr_out_dir = os.path.join(sr_work, "output")
                        log_lines.append(f"  EDSR fallback OK: {info2}")
                    else:
                        log_lines.append(f"  EDSR fallback GAGAL: {info2}")
        else:
            log_lines.append("  EDSR dilewati (--skip-edsr)")

        # 3) Ukur per lubang: RAW (skala 1) + Bicubic x4 + EDSR x4, masing-
        #    masing dengan SEMUA varian fitting (MIC/MCC/LS/AREA) dari mask
        #    Otsu yang sama — paritas penuh antar sumber gambar.
        seconds = round(time.time() - t_photo, 1)
        n_rows = 0
        for lid in LIDS:
            crop = cv2.imread(crop_paths[lid], cv2.IMREAD_GRAYSCALE)
            if crop is None:
                log_lines.append(f"  {lid}: crop tidak bisa dibaca")
                n_rows += _write_fit_rows(
                    csv_writer, photo_file, photo_meta, lid, "RAW", None,
                    mmpp, edsr_path, seconds)
                n_rows += _write_fit_rows(
                    csv_writer, photo_file, photo_meta, lid, "BICUBIC", None,
                    mmpp / 4, edsr_path, seconds)
                if edsr_out_dir:
                    n_rows += _write_fit_rows(
                        csv_writer, photo_file, photo_meta, lid, "EDSR", None,
                        mmpp / 4, edsr_path, seconds)
                continue

            # RAW: crop native, fitting skala 1.0, mmpp penuh.
            fits = _fits_for_image(crop, 1.0, lid, "RAW", log_lines)
            n_rows += _write_fit_rows(
                csv_writer, photo_file, photo_meta, lid, "RAW", fits,
                mmpp, edsr_path, seconds)

            # Bicubic x4: resize INTER_CUBIC, fitting skala 4.0, mmpp/4.
            try:
                bic = cv2.resize(crop, None, fx=SR_SCALE, fy=SR_SCALE,
                                 interpolation=cv2.INTER_CUBIC)
            except Exception as exc:  # noqa: BLE001
                log_lines.append(f"  {lid} BICUBIC resize exception: {exc}")
                bic = None
            fits = _fits_for_image(bic, float(SR_SCALE), lid, "BICUBIC",
                                   log_lines) if bic is not None else None
            n_rows += _write_fit_rows(
                csv_writer, photo_file, photo_meta, lid, "BICUBIC", fits,
                mmpp / 4, edsr_path, seconds)

            # EDSR x4 (bila ada output): fitting skala 4.0, mmpp/4.
            if edsr_out_dir is not None:
                try:
                    up = cv2.imread(os.path.join(edsr_out_dir, f"{lid}.png"),
                                    cv2.IMREAD_GRAYSCALE)
                    if up is None:
                        raise RuntimeError("file EDSR tidak ada")
                except Exception as exc:  # noqa: BLE001
                    log_lines.append(f"  {lid} EDSR exception: {exc}")
                    up = None
                fits = _fits_for_image(up, float(SR_SCALE), lid, "EDSR",
                                       log_lines) if up is not None else None
                n_rows += _write_fit_rows(
                    csv_writer, photo_file, photo_meta, lid, "EDSR", fits,
                    mmpp / 4, edsr_path, seconds)

        total = round(time.time() - t_photo, 1)
        log_lines.append(f"  SELESAI {photo_file}: {n_rows} baris, "
                         f"edsr_path={edsr_path}, edsr {edsr_seconds} dtk, "
                         f"total {total} dtk")
        print(f"  OK {photo_file}: {n_rows} baris, EDSR={edsr_path}, "
              f"{total} dtk", flush=True)
        return True, edsr_path
    except Exception as exc:  # noqa: BLE001
        import traceback
        total = round(time.time() - t_photo, 1)
        log_lines.append(f"  GAGAL {photo_file} ({total} dtk): "
                         f"{type(exc).__name__}: {exc}")
        log_lines.append(traceback.format_exc())
        print(f"  GAGAL {photo_file}: {exc}", flush=True)
        return False, edsr_path


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="EDSR x4 pada SUBSET foto sweep, lalu ukur crop dengan "
                    "varian fitting MIC/MCC/LS/AREA.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=ALL_IN_EPILOG)
    ap.add_argument("photo_dir", nargs="?", default=None,
                    help="folder berisi foto sweep (PNG/JPG); bila tidak "
                         "diisi, pakai folder default mode ALL-IN "
                         "(lihat epilog --help)")
    ap.add_argument("--sweep-log", default=None,
                    help="path sweep_log.csv (opsional; tanpa ini dicari "
                         "otomatis, bila tidak ketemu -> first-n)")
    ap.add_argument("--output-dir", default=None,
                    help="folder output (default: <photo-dir>/../edsr_subset)")
    ap.add_argument("--rule", choices=["sharpest-per-exposure", "first-n"],
                    default="sharpest-per-exposure",
                    help="aturan pilih subset (default: "
                         "sharpest-per-exposure: foto tertajam per exposure "
                         "menurut kolom sharpness sweep log + foto tengah; "
                         "bebas-GT, TIDAK PERNAH memakai lolos/bias)")
    ap.add_argument("--limit", type=int, default=12,
                    help="maksimal foto TOTAL di semua resolusi (default: "
                         "12 — EDSR berat, jadi 12 adalah kompromi antara "
                         "cakupan dan waktu jalan; kandidat per resolusi "
                         "di-interleave round-robin lalu dipotong di limit; "
                         "bisa dinaikkan dengan --limit N)")
    ap.add_argument("--resolutions", default=None,
                    help="resolusi sumber yang dipilih, dipisah koma, "
                         "mis. \"2K,720\" atau \"2K\" (case-insensitive; "
                         "pilihan: 4K, 2K, 1080, 720; default: semua "
                         "resolusi yang ada di sweep log)")
    ap.add_argument("--ui-root", default=None,
                    help="root repo UI skripsi (default: path UI Eril)")
    ap.add_argument("--clean-root", default=None,
                    help="root skripsi-clean (default: ~/workspace/skripsi-clean)")
    ap.add_argument("--edsr-script", default=None,
                    help="path edsr_script.py UI (default: <ui-root>/core/sr_engine/edsr_script.py)")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="timeout EDSR per foto, detik (default: 1800)")
    ap.add_argument("--skip-edsr", action="store_true",
                    help="ukur RAW + Bicubic saja (tes tanpa torch/EDSR)")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    args = ap.parse_args()
    def _alarm(title, msg):
        if args.alarm and send_alarm is not None:
            send_alarm(title, msg)

    # Validasi --resolutions (tag tidak dikenal -> berhenti dengan pesan
    # jelas, bukan traceback di tengah jalan).
    try:
        args.resolutions = parse_resolutions_arg(args.resolutions)
    except ValueError as exc:
        ap.error(str(exc))

    # Mode ALL-IN: tanpa argumen, resolve folder foto default berurutan.
    if args.photo_dir is None:
        args.photo_dir = resolve_default_photo_dir()
        if args.photo_dir is None:
            print("ERROR: tidak ada folder foto default yang ditemukan.",
                  file=sys.stderr)
            print("Folder yang dicoba (berurutan):", file=sys.stderr)
            for cand in DEFAULT_PHOTO_DIRS:
                print(f"  - {cand}", file=sys.stderr)
            print("Jalankan dengan folder foto sebagai argumen, contoh:",
                  file=sys.stderr)
            print("  python run_edsr_subset.py D:/captures", file=sys.stderr)
            _alarm("EDSR subset dibatalkan", "Tidak ada folder foto.")
            return 2
        print(f"Mode ALL-IN: folder foto default dipakai: {args.photo_dir}",
              flush=True)
    if not os.path.isdir(args.photo_dir):
        print(f"ERROR: folder tidak ada: {args.photo_dir}", file=sys.stderr)
        _alarm("EDSR subset dibatalkan", "Folder foto tidak ada.")
        return 2

    # Auto-discovery sweep log bila --sweep-log tidak diberikan.
    sweep_log_auto = False
    if args.sweep_log is None:
        found = find_sweep_log()
        if found is not None:
            args.sweep_log = found
            sweep_log_auto = True
            print(f"Mode ALL-IN: sweep log ditemukan otomatis: {found}",
                  flush=True)
        else:
            print("Mode ALL-IN: sweep log tidak ditemukan (auto-discovery) "
                  "-> fallback first-n, dicatat di log.", flush=True)

    home = os.path.expanduser("~")
    if args.ui_root is None:
        args.ui_root = os.path.join(
            home, "workspace", "measurement",
            "ErilW-measurement-a48b6f531ee31f233a49d10eb7237094947d4f66")
    if args.clean_root is None:
        args.clean_root = os.path.join(home, "workspace", "skripsi-clean")
    if args.edsr_script is None:
        args.edsr_script = os.path.join(
            args.ui_root, "core", "sr_engine", "edsr_script.py")
    if args.output_dir is None:
        args.output_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.photo_dir)), "edsr_subset")
    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    log_path = os.path.join(args.output_dir, "edsr_run_log.txt")
    csv_path = os.path.join(args.output_dir, "edsr_measurements.csv")
    log_lines = [f"=== run_edsr_subset.py {datetime.now():%Y-%m-%d %H:%M:%S} ===",
                 "ATURAN MENGIKAT (Eril, 5 Des 2026): GT VMS HANYA untuk "
                 "scoring setelah pengukuran selesai; GT tidak memengaruhi "
                 "penerimaan foto, identifikasi lubang, atau pemilihan "
                 "subset (subset memakai sharpness bebas-GT saja).",
                 "varian_fitting=RAW/BICUBIC/EDSR x MIC/MCC/LS(Kasa)/AREA "
                 "(PARITAS PENUH: EDSR diukur dengan varian fitting yang "
                 "sama dengan RAW/Bicubic, dari mask Otsu yang sama; "
                 "kolom method di CSV = <sumber>-<fit>, mis. EDSR-MCC). "
                 "Tepi yang dipakai HANYA Otsu — Canny/Zernike tidak "
                 "dipakai di script subset ini.",
                 f"photo_dir={os.path.abspath(args.photo_dir)}",
                 f"sweep_log={args.sweep_log}",
                 f"sweep_log_auto_discovery={sweep_log_auto} "
                 f"(tanpa --sweep-log dicari otomatis; bila tidak ketemu "
                 f"-> fallback first-n)",
                 f"rule={args.rule} limit={args.limit} "
                 f"(limit = TOTAL di semua resolusi) "
                 f"resolutions={','.join(args.resolutions) if args.resolutions else 'semua yang ada di log'} "
                 f"skip_edsr={args.skip_edsr} timeout={args.timeout}",
                 f"edsr_script={args.edsr_script}",
                 f"clean_root={args.clean_root}",
                 f"output_dir={args.output_dir}"]

    picked, sel_note = select_subset(args.photo_dir, args.sweep_log,
                                     args.rule, args.limit, args.resolutions)
    log_lines.append(f"subset: {sel_note}")
    print(f"Subset: {sel_note}", flush=True)
    for p in picked:
        print(f"  - {os.path.basename(p['path'])} "
              f"res={p['resolution']} bri={p.get('brightness')} "
              f"exp={p['exposure']} focus={p['focus']} "
              f"sat={p['saturation']} con={p['contrast']} "
              f"({p['source']})", flush=True)
        log_lines.append(f"  picked: {os.path.basename(p['path'])} "
                         f"res={p['resolution']} bri={p.get('brightness')} "
                         f"exp={p['exposure']} focus={p['focus']} "
                         f"sat={p['saturation']} con={p['contrast']} "
                         f"({p['source']})")
    if not picked:
        print("TIDAK ADA foto dipilih — berhenti.", flush=True)
        log_lines.append("TIDAK ADA foto dipilih — berhenti.")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(log_lines) + "\n")
        _alarm("EDSR subset dibatalkan", "Tidak ada foto dipilih.")
        return 1

    # CSV lama (sebelum kolom resolution / brightness) tidak boleh
    # di-append begitu saja — baris baru akan geser kolom. Pindahkan ke
    # file arsip dan tulis header baru (dengan kolom resolution +
    # brightness).
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        with open(csv_path, encoding="utf-8") as fh:
            old_header = fh.readline()
        if "resolution" not in old_header or "brightness" not in old_header:
            legacy = os.path.join(
                args.output_dir,
                "edsr_measurements_no_res_%s.csv"
                % datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.rename(csv_path, legacy)
            log_lines.append(f"CSV lama tanpa kolom resolution/brightness dipindah ke "
                             f"{legacy} (header baru ditulis)")
            print(f"CSV lama tanpa kolom resolution/brightness dipindah ke {legacy}",
                  flush=True)

    new_csv = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    n_ok = n_fail = 0
    edsr_paths = {}  # edsr_path -> [nama foto]; dua jalur TIDAK BOLEH digabung
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if new_csv:
            writer.writeheader()
        for i, meta in enumerate(picked, 1):
            print(f"[{i}/{len(picked)}] {os.path.basename(meta['path'])} ...",
                  flush=True)
            ok, edsr_path = process_photo(meta, args, writer, log_lines)
            fh.flush()
            edsr_paths.setdefault(edsr_path, []).append(
                os.path.basename(meta['path']))
            if ok:
                n_ok += 1
            else:
                n_fail += 1

    log_lines.append("=== edsr_path per foto (JANGAN digabung lintas jalur "
                     "dalam satu perbandingan) ===")
    for pth in sorted(edsr_paths):
        log_lines.append(f"  {pth}: {len(edsr_paths[pth])} foto: "
                         f"{', '.join(edsr_paths[pth])}")
    if len(edsr_paths) > 1:
        log_lines.append("PERINGATAN: lebih dari satu jalur EDSR terpakai "
                         "dalam run ini (mis. ui + fallback) — bandingkan "
                         "EDSR per edsr_path, jangan digabung; kolom "
                         "edsr_path di CSV membedakan tiap baris.")
    log_lines.append(f"=== SELESAI: OK {n_ok} foto, GAGAL {n_fail} foto "
                     f"-> {csv_path} ===")
    print(f"SELESAI: OK {n_ok} foto, GAGAL {n_fail} foto -> {csv_path}",
          flush=True)
    _alarm("EDSR subset selesai", f"OK: {n_ok} foto | gagal: {n_fail} foto")
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(log_lines) + "\n")
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
