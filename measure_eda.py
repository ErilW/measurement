#!/usr/bin/env python3
# ATURAN MENGIKAT (Eril, 5 Des 2026, "mati la") — GT VMS HANYA UNTUK SKOR:
# GT dipakai HANYA untuk menghitung skor SETELAH pengukuran selesai
# (error, MAE, bias, SD, MaxAE, pass rate). GT TIDAK BOLEH mempengaruhi
# penerimaan foto, identifikasi lubang, penghentian sweep, pemilihan
# subset, atau variabel prediktor apa pun. TIDAK ADA scale2, scale3, atau
# koreksi yang dipasang ke GT dengan nama apa pun. Setiap besaran yang
# diturunkan dari GT HARUS diberi label sebagai diagnostik skor
# (mis. kolom esf_shift_vs_gt_px / esf_shift_vs_gt_mm) dan TIDAK BOLEH
# dipakai sebagai prediktor dalam korelasi/mediasi.
"""measure_eda.py — Pengukuran EDA per foto per lubang untuk sweep kamera.

Jalan SETELAH capture (sweep_capture.py): baca folder foto plat yang
sudah diambil, ukur tiap lubang dengan BANYAK varian metode, tulis SATU
baris per (foto, lubang) ke CSV — ditulis bertahap (append + flush per
foto) supaya crash di tengah jalan tidak menghilangkan foto sebelumnya.

Konteks (mengikat):
  - Foto plat baja 11 lubang, tinggi 10L, lampu 24V. Resolusi bisa
    4K (3840x2160), 2K (2560x1440), 1080 (1920x1080), atau 720
    (1280x720) — kolom `resolution` + `width_px` dicatat per foto,
    dan mm/px SELALU mengikuti lebar citra aktual (mm/px 4K x 3840 /
    lebar), bukan asumsi 4K.
  - Nama file membawa setting:
    {n}[_{RES}]_f{focus}_c{contrast}_s{sat}_e{exposure}[_b{pwm}][_r{rep}].png
    (mis. 4_4K_f444_c255_s0_e-6_b128_r1.png; b128 = PWM lampu 128 dari
    sweep v2; file v1 tanpa _b berarti lampu 24V penuh tanpa kontrol
    PWM, kolom brightness kosong). RES di {4K, 2K, 1080, 720}; file
    tanpa tag RES diinfer dari lebar citra aktual (3840->4K, 2560->2K,
    1920->1080, 1280->720; lebar lain -> label 'WxH', pengukuran tetap
    jalan). Kolom `brightness` (PWM 0-255) dicatat per foto dari tag _b.
  - Ground truth = VMS (SmartScope PT XYZ). GT dipakai HANYA untuk skor
    (error = terukur - GT), TIDAK PERNAH untuk mengoreksi pengukuran.
  - Skrip ini TIDAK menghapus/mengubah foto input apa pun.

Varian per lubang (semua dari crop yang SAMA; kalibrasi hanya mengubah mm/px):
  - Tepi (edge): otsu, canny, zernike-approx (aproksimasi sub-pixel,
    BUKAN momen penuh — lihat komentar edge_zernike_approx), adaptive
    (threshold lokal Gaussian), clahe-otsu (CLAHE + Otsu),
    canny-steger (sub-pixel: Canny + interpolasi parabola gradien,
    Cheng et al. 2025), canny-zernike (sub-pixel: Canny + momen
    Zernike A11/A20 penuh, Du et al. 2026).
  - Pasang (fitting): mic, mcc, kasa (Kasa algebraic LS), area, ransac
    (RANSAC 3-point/circumcircle + refit Kasa pada inlier; deterministik,
    seed 0 — otomatis seperti operator VMS yang pilih 3 titik bagus).
  - Kalibrasi: wplat, bottom.
  Total 7 x 5 x 2 = 70 varian diameter (mm) + 70 kolom error.
  Parameter segmentasi (blur/close/blur-type + parameter tiap metode
  tepi) bisa diubah lewat CLI (--blur-k, --close-k, --blur-type,
  --edge, --adaptive-block, --adaptive-c, --clahe-clip); nilai
  blur/close ditulis di skala 1 dan di-scale otomatis dengan skala
  gambar (5 -> 21 di skala 4, seperti mic_kernel_params).

Metrik citra per lubang — prediktor UTAMA (bebas GT, dipakai untuk
korelasi/mediasi): gray_crop, r50_px (jari-jari mentah 50% tepi, px),
esf_width_px, plateau, dark_level, edge_contrast, sat_frac.
Diagnostik SKOR saja (mengandung GT, BUKAN prediktor): esf_shift_vs_gt_px,
esf_shift_vs_gt_mm (r50 - r_gt dari GT VMS).

Ketahanan: try/except di sekeliling SETIAP foto, SETIAP lubang, dan SETIAP
varian. Kegagalan menulis sel kosong + catatan di kolom errors dan TIDAK
pernah menghentikan run.

Cara jalan (di laptop Windows, Python + OpenCV):
  python measure_eda.py              # MODE ALL-IN: semua foto di folder
                                     # default + semua 24 varian (lihat --help)
  python measure_eda.py D:/captures
  python measure_eda.py D:/captures --output hasil.csv --limit 5
  python measure_eda.py D:/captures --crops-dir D:/captures/crops_eda
"""
import argparse
import csv
from datetime import datetime
import glob
import itertools
import math
import os
import re
import sys

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# KONSTANTA (boleh diedit di atas script)
# ---------------------------------------------------------------------------
LIDS = [f"L{i:02d}" for i in range(1, 12)]

# GT VMS (SmartScope PT XYZ) — HANYA untuk skor, bukan koreksi.
GT_VMS = {"L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
          "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
          "L09": 5.163, "L10": 8.157, "L11": 12.089}

# Posisi lubang acuan di foto 4K (plat_001110_anotasi_GT_baru.json).
REF_CENTERS = {"L01": (2117, 602), "L02": (1461, 617), "L03": (1736, 710),
               "L04": (1967, 755), "L05": (1704, 902), "L06": (2175, 958),
               "L07": (1473, 991), "L08": (1907, 1043), "L09": (1688, 1300),
               "L10": (1439, 1324), "L11": (2137, 1339)}

# mm/px kalibrasi 4K (dari calib papan catur, tes terang 10L).
MMPP_W_PLAT_4K = 0.11591877043247223
MMPP_BOTTOM_4K = 0.11607089638710022

# Resolusi yang dikenal: (lebar, tinggi, label). Tag nama file
# {n}_{RES}_f... dengan RES di {4K, 2K, 1080, 720}; file TANPA tag
# dianggap 4K HANYA bila lebar citranya memang 3840 — penentuan akhir
# selalu dari lebar citra aktual (lihat resolve_resolution).
RESOLUTIONS = [(3840, 2160, "4K"), (2560, 1440, "2K"),
               (1920, 1080, "1080"), (1280, 720, "720")]
RESOLUTION_BY_WIDTH = {w: label for w, _h, label in RESOLUTIONS}

CROP_FACTOR = 3.1  # sisi crop = 3.1 x diameter px terdeteksi

EDGES = ["otsu", "canny", "zernike-approx", "adaptive", "clahe-otsu",
         "canny-steger", "canny-zernike"]
# Tepi yang titiknya sudah sub-pixel (array float (N,1,2)), bukan kontur
# piksel bulat: di loop fitting, points-nya dipakai langsung (bukan
# lewat contour_points).
SUBPIXEL_EDGES = {"zernike-approx", "canny-steger", "canny-zernike"}
FITS = ["mic", "mcc", "kasa", "area", "ransac"]
CALIBS = ["wplat", "bottom"]

# Folder foto default mode ALL-IN (dicoba berurutan; yang pertama ada dan
# bisa dibaca yang dipakai). Bisa di-override dengan argumen photo_dir.
DEFAULT_PHOTO_DIRS = ["D:/captures",
                      "C:/Users/NPC/Documents/skripsi/captures/new_test",
                      "./captures"]


def resolve_default_photo_dir():
    """Cari folder foto default pertama yang ada dan bisa dibaca.

    Kembalikan path-nya, atau None bila tidak satu pun ada."""
    for cand in DEFAULT_PHOTO_DIRS:
        if os.path.isdir(cand) and os.access(cand, os.R_OK):
            return cand
    return None


ALL_IN_EPILOG = """MODE ALL-IN (tanpa argumen):
  Jalankan script ini tanpa argumen sama sekali, maka script jalan FULL
  dengan nilai default — tidak perlu setting satu-satu dulu:

    python measure_eda.py

  Yang dijalanin di mode all-in:
    - SEMUA foto di folder default (bukan sebagian, bukan satu foto).
    - SEMUA 24 varian metode per lubang: fitting MIC/MCC/Kasa/area x
      tepi Otsu/Canny/Zernike-approx x kalibrasi wplat/bottom.
    - SEMUA metrik citra per lubang: gray_crop, r50_px, esf_width_px,
      plateau, dark_level, edge_contrast, sat_frac (prediktor bebas GT),
      plus esf_shift_vs_gt_px/mm sebagai diagnostik skor saja.
    - Kolom resolution + width_px per foto (tag nama file atau lebar
      citra aktual); mm/px mengikuti lebar citra aktual, bukan asumsi 4K.
    - Kolom brightness per foto (PWM lampu 0-255 dari tag _b di nama file;
      kosong untuk foto v1 tanpa tag _b — lampu 24V penuh tanpa PWM).
    - Output: eda_measurements.csv di sebelah script ini.
  Anti-timpa: bila file output sudah ada, script TIDAK menimpa diam-diam —
  nama output diberi akhiran stempel waktu
  (eda_measurements_YYYYMMDD_HHMMSS.csv), kecuali --overwrite dipakai.
  Folder foto default dicoba berurutan (yang pertama ada dipakai):
    1. D:/captures
    2. C:/Users/NPC/Documents/skripsi/captures/new_test
    3. ./captures
  Bila tidak satu pun folder di atas ada, script berhenti dengan pesan
  jelas (bukan traceback) — beri folder foto sebagai argumen.
  Semua nilai default di atas tetap bisa di-override: beri folder foto
  sebagai argumen, atau pakai --output / --limit / --crops-dir.
"""


def tol(gt):
    """Toleransi lolos (mm): <5 -> 0,05; 5-10 -> 0,1; >10 -> 0,2."""
    return 0.05 if gt < 5 else (0.1 if gt <= 10 else 0.2)


# Nama file: {n}[_{RES}]_f{focus}_c{contrast}_s{sat}_e{exposure}[_b{pwm}][_r{rep}].png
# RES opsional di {4K, 2K, 1080, 720} (mis. 4_4K_f444_c255_s0_e-6_b128_r1.png);
# _b{pwm} opsional = PWM lampu 0-255 dari sweep v2 (file v1 tanpa _b berarti
# lampu 24V penuh tanpa kontrol PWM, brightness kosong);
# _r{rep} ulangan (repeats) WAJIB diakomodasi — semua foto sweep punya
# _r1/_r2 (repeats=2). PERBAIKAN 5 Des 2026: regex lama tidak punya
# _r{rep} sehingga SEMUA foto sweep gagal match dan kolom setting
# (focus/contrast/saturation/exposure) kosong di CSV — analisis EDA
# tidak bisa mengaitkan setting kamera dengan bias. Jangan diulang:
# SETIAP tag opsional (_b dan _r) HARUS ada di regex dan diuji pada
# semua format nama file (dengan/tanpa RES, dengan/tanpa _b, dengan/
# tanpa _r) sebelum script dipakai.
# File tanpa tag RES dianggap 4K (lihat resolve_resolution).
FNAME_RE = re.compile(
    r"^(?P<n>\d+)(?:_(?P<res>4K|2K|1080|720))?_f(?P<focus>-?\d+)"
    r"_c(?P<contrast>-?\d+)_s(?P<sat>-?\d+)_e(?P<exposure>-?\d+)"
    r"(?:_b(?P<brightness>\d+))?(?:_r(?P<rep>\d+))?\.(png|jpg|jpeg)$",
    re.IGNORECASE)


def parse_filename(fname):
    """Ambil setting dari nama file; kosong bila tidak cocok pola.
    Kunci 'res' berisi tag resolusi bila ada ('' bila tidak ada);
    kunci 'brightness' berisi PWM lampu bila ada ('' bila tidak ada —
    file v1 tanpa tag _b); kunci 'repeat' berisi ulangan bila ada
    ('' bila tidak ada)."""
    m = FNAME_RE.match(fname)
    if not m:
        return {"focus": "", "contrast": "", "saturation": "",
                "exposure": "", "brightness": "", "res": "", "repeat": ""}
    return {"focus": m.group("focus"), "contrast": m.group("contrast"),
            "saturation": m.group("sat"), "exposure": m.group("exposure"),
            "brightness": m.group("brightness") or "",
            "res": (m.group("res") or "").upper(),
            "repeat": m.group("rep") or ""}


def resolve_resolution(photo_file, width=None, height=None):
    """Tentukan label resolusi satu foto.

    Urutan: (1) tag {RES} di nama file bila ada; (2) lebar citra aktual
    (3840->4K, 2560->2K, 1920->1080, 1280->720); (3) lebar lain ->
    label 'WxH' (mis. '1600x900') dan pengukuran TETAP jalan — hanya
    labelnya yang apa adanya, mm/px tetap ikut lebar aktual.
    Bila lebar tidak diketahui (foto gagal dibaca) dan tidak ada tag,
    kembalikan ''.
    """
    tag = parse_filename(photo_file).get("res", "")
    if tag:
        return tag
    if width is None:
        return ""
    label = RESOLUTION_BY_WIDTH.get(int(width))
    if label:
        return label
    if height is not None:
        return f"{int(width)}x{int(height)}"
    return f"{int(width)}"


# ---------------------------------------------------------------------------
# MIC — disalin dari ~/workspace/skripsi-clean/src/mic.py (+ scale_params.py)
# MIC = lingkaran terbesar yang muat di dalam siluet lubang. Distance
# transform HARUS DIST_MASK_PRECISE (Euclidean eksak); chamfer 5x5
# meremehkan jarak ~1,3% (~0,1 mm pada skala lubang).
# ---------------------------------------------------------------------------
def mic_kernel_params(scale, blur_k=5, close_k=5):
    """Parameter MIC untuk satu skala gambar. scale=1.0 -> (5, 5, 30).
    blur_k/close_k ditulis di skala 1 (default warisan 5) dan di-scale
    dengan skala gambar — 5 -> 21 di skala 4."""
    s = float(scale)
    k = int(round(float(blur_k) * s))
    if k % 2 == 0:
        k += 1
    k = max(k, 1)
    kc = int(round(float(close_k) * s))
    if kc % 2 == 0:
        kc += 1
    kc = max(kc, 1)
    return {"blur_k": k, "close_k": kc, "min_area": 30.0 * s * s}


def default_seg_params():
    """Parameter segmentasi default (baseline warisan): blur/close 5x5
    Gaussian, adaptive block 101 / C 5, CLAHE clipLimit 2,0, jendela
    Zernike 7x7. Nilai blur/close di skala 1 — di-scale otomatis."""
    return {"blur_k": 5, "close_k": 5, "blur_type": "gaussian",
            "adaptive_block": 101, "adaptive_c": 5, "clahe_clip": 2.0,
            "zernike_win": 7}


def _seg_params(params):
    """Gabung dict parameter yang diberikan dengan default (kunci yang
    tidak diberikan / None memakai default)."""
    p = default_seg_params()
    if params:
        for k, v in params.items():
            if v is not None and k in p:
                p[k] = v
    return p


def _scaled_blur_k(blur_k, scale):
    """Kernel blur di skala gambar (ganjil, >=1)."""
    k = int(round(float(blur_k) * float(scale)))
    if k % 2 == 0:
        k += 1
    return max(k, 1)


def apply_blur(gray, blur_k, blur_type="gaussian"):
    """Blur sebelum threshold/deteksi tepi. blur_k = ukuran kernel
    AKHIR (sudah di-scale dengan skala gambar oleh pemanggil).
    gaussian = GaussianBlur (warisan); bilateral = bilateralFilter
    (Cheng et al. 2025 memakai bilateral sebagai denoising yang tidak
    mengaburkan tepi) dengan d = blur_k, sigmaColor = sigmaSpace = 75."""
    k = int(blur_k)
    if k % 2 == 0:
        k += 1
    k = max(k, 1)
    if blur_type == "bilateral":
        return cv2.bilateralFilter(gray, k, 75, 75)
    return cv2.GaussianBlur(gray, (k, k), 0)


def _pick_component(binary, min_area):
    """Pilih komponen terhubung terdekat pusat crop dari citra biner.
    Kembalikan mask uint8 komponen itu, atau None."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    h, w = binary.shape
    centre = np.array([w / 2.0, h / 2.0])
    best_label, best_dist = None, None
    for label in range(1, n):
        if stats[label, cv2.CC_STAT_AREA] < min_area:
            continue
        d = float(np.hypot(*(centroids[label] - centre)))
        if best_dist is None or d < best_dist:
            best_label, best_dist = label, d
    if best_label is None:
        return None
    return np.where(labels == best_label, 255, 0).astype(np.uint8)


def _close_and_pick(binary, close_k, min_area):
    """MORPH_CLOSE (elips) lalu pilih komponen terdekat pusat."""
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (close_k, close_k)))
    return _pick_component(binary, min_area)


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


def segment_hole_mask(gray_roi, scale=1.0, params=None):
    """Segmentasi siluet lubang di dalam satu crop (blur -> Otsu ->
    closing -> komponen terdekat pusat crop = lubang target).
    Kembalikan mask uint8 terisi, atau None. scale=1.0, parameter
    default -> kernel blur/close 5, min-area 30. Parameter lewat
    dict params (lihat default_seg_params); blur/close di-scale
    dengan skala gambar."""
    p = _seg_params(params)
    kp = mic_kernel_params(scale, p["blur_k"], p["close_k"])
    blur = apply_blur(gray_roi, kp["blur_k"], p["blur_type"])
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    return _close_and_pick(binary, kp["close_k"], kp["min_area"])


def segment_hole_mask_adaptive(gray_roi, scale=1.0, params=None):
    """Segmentasi dengan threshold ADAPTIF Gaussian (bukan Otsu global):
    tiap piksel dibandingkan dengan rata-rata lokal di jendela
    block x block dikurangi C. Cocok bila cahaya tidak rata di dalam
    crop. CATATAN (diuji 6 Des 2026, 4 foto): di citra kita daerah
    seragam (interior lubang terang DAN plat gelap) sama-sama lolos
    ambang lokal, jadi mask cenderung kegedean sistematis
    (bias +0,15..+0,30 mm) — metode ini kalah dari Otsu di foto ini.
    Tetap disediakan sebagai varian eksperimen (perintah Eril)."""
    p = _seg_params(params)
    kp = mic_kernel_params(scale, p["blur_k"], p["close_k"])
    blur = apply_blur(gray_roi, kp["blur_k"], p["blur_type"])
    h, w = blur.shape
    block = int(p["adaptive_block"])
    if block % 2 == 0:
        block += 1
    # blockSize harus ganjil dan lebih kecil dari sisi crop.
    block = max(3, min(block, (min(h, w) // 2) * 2 - 1))
    binary = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block, float(p["adaptive_c"]))
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    return _close_and_pick(binary, kp["close_k"], kp["min_area"])


def segment_hole_mask_clahe(gray_roi, scale=1.0, params=None):
    """Segmentasi CLAHE + Otsu (Pradhan & Sarlo 2026 memakai
    CLAHE-and-threshold sebagai salah satu mask): CLAHE
    (clipLimit, tile 8x8) menaikkan kontras lokal dulu, baru blur
    dan Otsu global. Diuji 6 Des 2026, 4 foto: sedikit di bawah Otsu
    (MAE Kasa 0,070-0,140 vs Otsu 0,059-0,119) — dekat, bukan menang."""
    p = _seg_params(params)
    kp = mic_kernel_params(scale, p["blur_k"], p["close_k"])
    enh = cv2.createCLAHE(clipLimit=float(p["clahe_clip"]),
                          tileGridSize=(8, 8)).apply(gray_roi)
    blur = apply_blur(enh, kp["blur_k"], p["blur_type"])
    _, binary = cv2.threshold(blur, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    if binary[h // 2, w // 2] == 0:
        binary = cv2.bitwise_not(binary)
    return _close_and_pick(binary, kp["close_k"], kp["min_area"])


def largest_contour(mask):
    """Kontur terluas dari sebuah mask; None bila tidak ada."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)

# ---------------------------------------------------------------------------
# DETEKSI — disalin dari ~/workspace/tes_terang_10l/ukur_satu_foto.py
# (baris ~267-560: detect_holes_dark, detect_holes_full_frame,
# detect_plate_and_holes, match_hole_pattern; plus find_plate_roi dan
# _plate_from_binary yang dipakai detect_plate_and_holes).
# Urutan percobaan per foto: dark -> full_frame -> plate_roi.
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
    """Pipeline siluet plat + kontur multi-threshold."""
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
    """Deteksi lubang foto GELAP: Otsu -> kontur terang terbesar = backlight
    -> anak gelap terbesar di dalamnya = plat -> deteksi lubang di dalam
    mask plat. Diverifikasi 11/11 inlier pattern-match pada foto 16v."""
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
    acuan, lalu verifikasi jumlah inlier). Menetapkan identitas L01..L11
    pada lubang yang terdeteksi.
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
# METRIK CITRA (ESF) — radial_profile + cross_radius disalin dari
# ~/workspace/tes_terang_10l/esf_terang.py, dengan dua penyesuaian:
#   - cross_radius di sini mencari persilangan ke DUA arah (naik/turun),
#     karena arah terang-gelap profil bergantung pada setting lampu;
#   - plateau/dark diambil dari profil apa adanya (dalam vs luar lubang),
#     nama kolom dipertahankan apa pun arahnya.
# ---------------------------------------------------------------------------
def radial_profile(img, cx, cy, r_max):
    """Rata-rata gray pada lingkaran berjari-jari r, r = 0..r_max.
    720 sudut per jari-jari."""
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
    """Jari-jari (sub-pixel, interpolasi linear) saat profil radial pertama
    kali melewati `level`, ke arah mana pun. NaN bila tidak pernah lewat."""
    if len(rp) < 2 or not np.isfinite(level):
        return float("nan")
    for i in range(len(rp) - 1):
        y0, y1 = rp[i], rp[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if (y0 - level) * (y1 - level) <= 0 and y0 != y1:
            return float(i + (level - y0) / (y1 - y0))
    return float("nan")


def compute_image_metrics(crop, ccx, ccy, r_otsu, gt_mm, mmpp_wplat):
    """Metrik citra satu lubang dari crop-nya. Semua dibungkus try/except
    oleh pemanggil; di sini kegagalan dilempar sebagai ValueError.

    plateau_bright = median profil di DALAM lubang (r < 0,3*r_otsu).
    dark_level     = median profil di LUAR lubang (r > 1,3*r_otsu).
    edge_contrast  = |plateau_bright - dark_level|.
    r50            = jari-jari saat profil melewati titik tengah keduanya.
    r50_px         = r50 mentah (px, TANPA GT) — prediktor utama bebas GT.
    esf_shift_vs_gt = r50 - r_gt (r_gt dari GT VMS) — DIAGNOSTIK SKOR SAJA,
                     mengandung GT, TIDAK BOLEH dipakai sebagai prediktor.
    esf_width      = |r(10%) - r(90%)| lebar transisi tepi.
    sat_frac       = fraksi piksel crop >= 250.
    """
    h, w = crop.shape
    r_max = int(min(h, w) // 2) - 1
    if r_max <= 5 or not np.isfinite(r_otsu) or r_otsu <= 0:
        raise ValueError("crop/r_otsu tidak valid untuk profil radial")
    rp = radial_profile(crop, ccx, ccy, r_max)

    inner = rp[:max(3, int(0.3 * r_otsu))]
    outer_idx = int(1.3 * r_otsu) + 1
    if outer_idx >= len(rp) - 2:
        raise ValueError("crop terlalu kecil untuk dark_level")
    outer = rp[outer_idx:]
    plateau = float(np.median(inner))
    dark = float(np.median(outer))
    mid = (plateau + dark) / 2.0
    r50 = cross_radius(rp, mid)
    r10 = cross_radius(rp, dark + 0.1 * (plateau - dark))
    r90 = cross_radius(rp, dark + 0.9 * (plateau - dark))
    width = (abs(r10 - r90) if np.isfinite(r10) and np.isfinite(r90)
             else float("nan"))
    r_gt_px = (gt_mm / 2.0) / mmpp_wplat
    shift_px = r50 - r_gt_px if np.isfinite(r50) else float("nan")
    return {
        "gray_crop": float(crop.mean()),
        # Prediktor utama bebas GT: r50 mentah, tanpa pengurangan GT.
        "r50_px": float(r50),
        # Diagnostik SKOR saja (mengandung GT): geser tepi lawan GT.
        # BUKAN prediktor — jangan dipakai dalam korelasi/mediasi.
        "esf_shift_vs_gt_px": float(shift_px),
        "esf_shift_vs_gt_mm": float(shift_px * mmpp_wplat),
        "esf_width_px": float(width),
        "plateau": plateau,
        "plateau_bright": plateau,
        "dark_level": dark,
        "edge_contrast": float(abs(plateau - dark)),
        "sat_frac": float((crop >= 250).mean()),
    }


# ---------------------------------------------------------------------------
# TEPI (EDGE) — tiga cara mengambil tepi lubang dari crop yang sama.
# Setiap fungsi kembalikan (mask_terisi, contour/points) atau (None, None).
# ---------------------------------------------------------------------------
def edge_otsu(crop, scale=1.0, params=None):
    """Tepi Otsu: segment_hole_mask -> mask + kontur terluas."""
    mask = segment_hole_mask(crop, scale=scale, params=params)
    if mask is None:
        return None, None
    return mask, largest_contour(mask)


def edge_adaptive(crop, scale=1.0, params=None):
    """Tepi adaptive: segment_hole_mask_adaptive -> mask + kontur."""
    mask = segment_hole_mask_adaptive(crop, scale=scale, params=params)
    if mask is None:
        return None, None
    return mask, largest_contour(mask)


def edge_clahe_otsu(crop, scale=1.0, params=None):
    """Tepi CLAHE-Otsu: segment_hole_mask_clahe -> mask + kontur."""
    mask = segment_hole_mask_clahe(crop, scale=scale, params=params)
    if mask is None:
        return None, None
    return mask, largest_contour(mask)


def edge_canny(crop, expected_d_px=None, scale=1.0, params=None):
    """Tepi Canny: Canny (ambang 50/150 di skala 1, di-scale 1/skala —
    lihat _canny_thresholds), kontur terluas = tepi lubang;
    mask terisi dibuat dari kontur itu (untuk MIC). Bila expected_d_px
    diketahui, hanya kontur yang luasnya >= 15% luas lubang yang
    diharapkan DAN pusatnya dekat pusat crop yang dipertimbangkan —
    fragmen busur tipis (luas kecil tapi bentang besar) ditolak."""
    p = _seg_params(params)
    kp = mic_kernel_params(scale, p["blur_k"], p["close_k"])
    blur = apply_blur(crop, kp["blur_k"], p["blur_type"])
    lo, hi = _canny_thresholds(scale)
    edges = cv2.Canny(blur, lo, hi)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
    h, w = crop.shape
    ccx, ccy = w / 2.0, h / 2.0
    if expected_d_px:
        min_area = 0.15 * math.pi * (expected_d_px / 2.0) ** 2
        gate = 0.35 * expected_d_px
        cands = []
        for c in contours:
            if cv2.contourArea(c) < max(30.0, min_area):
                continue
            m = cv2.moments(c)
            if m["m00"] <= 0:
                continue
            if math.hypot(m["m10"] / m["m00"] - ccx,
                          m["m01"] / m["m00"] - ccy) > gate:
                continue
            cands.append(c)
        if not cands:
            return None, None
        contour = max(cands, key=cv2.contourArea)
    else:
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 30:
            return None, None
    mask = np.zeros(crop.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask, contour


def edge_zernike_approx(crop, ccx, ccy, r_otsu):
    """Tepi zernike-approx (APROKSIMASI sub-pixel, bukan momen penuh):
    360 profil radial; tiap sudut dicari puncak |gradien| dengan interpolasi
    parabola (radius tepi sub-pixel per sudut); 360 titik sub-pixel itu
    membentuk kontur; mask terisi dibuat dari kontur itu (untuk MIC).
    Pencarian puncak dibatasi di jendela [0,5*r_otsu .. 1,5*r_otsu] supaya
    tidak menangkap tepi lubang tetangga. Kembalikan (mask, points)
    atau (None, None) bila titik valid < 90."""
    h, w = crop.shape
    r_max = int(min(h, w) // 2) - 1
    if r_max <= 5 or not np.isfinite(r_otsu) or r_otsu <= 0:
        return None, None
    lo = max(3, int(0.5 * r_otsu))
    hi = min(r_max - 1, int(1.5 * r_otsu))
    if hi <= lo + 2:
        return None, None
    thetas = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    points = []
    for k in range(360):
        rs = np.arange(0, r_max + 1)
        xs = np.clip(np.round(ccx + rs * ct[k]).astype(int), 0, w - 1)
        ys = np.clip(np.round(ccy + rs * st[k]).astype(int), 0, h - 1)
        prof = crop[ys, xs].astype(np.float64)
        grad = np.abs(np.gradient(prof))
        seg = grad[lo:hi + 1]
        j = int(np.argmax(seg)) + lo
        # Interpolasi parabola pada |gradien| di sekitar puncak.
        r_edge = float(j)
        if 0 < j < len(grad) - 1:
            fm, f0, fp = grad[j - 1], grad[j], grad[j + 1]
            denom = fm - 2.0 * f0 + fp
            if denom < 0:
                off = 0.5 * (fm - fp) / denom
                r_edge = float(j + np.clip(off, -1.0, 1.0))
        points.append((ccx + r_edge * ct[k], ccy + r_edge * st[k]))
    if len(points) < 90:
        return None, None
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    mask = np.zeros(crop.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask, pts


def _canny_thresholds(scale):
    """Ambang Canny (rendah, tinggi) untuk satu skala gambar. Ambang
    ditulis di skala 1 (50/150, warisan) dan DI-SCALE 1/scale: tepi
    yang sama tersebar di scale x lebih banyak piksel, jadi magnitudo
    gradiennya ~1/scale — ambang tetap akan buta di skala 4 (diuji
    6 Des 2026: blur 21 + Canny 50/150 di crop bicubic 4x memberi
    NOL piksel tepi, magnitudo maks cuma 71). Skala 1 tidak berubah."""
    s = max(float(scale), 1e-6)
    lo = int(round(50.0 / s))
    hi = int(round(150.0 / s))
    return max(5, lo), max(10, hi)


def _bilinear(img, xs, ys):
    """Sampel bilinear citra 2D di koordinat (xs, ys) float (di luar
    citra dijepit ke tepi). Dipakai Steger untuk gradien di +-1 px."""
    h, w = img.shape
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    fx = xs - x0
    fy = ys - y0
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)
    return (img[y0c, x0c] * (1 - fx) * (1 - fy)
            + img[y0c, x1c] * fx * (1 - fy)
            + img[y1c, x0c] * (1 - fx) * fy
            + img[y1c, x1c] * fx * fy)


def _mask_from_points(shape, pts, ccx=None, ccy=None):
    """Mask terisi dari titik-titik tepi (untuk MIC — MIC butuh mask).
    Titik sub-pixel dibulatkan ke int32 (seperti zernike-approx).
    PENTING: fillPoly butuh titik terurut melingkar — titik Canny
    datang dalam urutan scan (bukan sudut), jadi bila ccx/ccy
    diberikan, titik diurutkan dulu menurut sudut terhadap pusat
    lubang; tanpa pengurutan, fillPoly membuat poligon yang
    berpotongan sendiri dan mask-nya salah (MIC ikut salah).
    MASK SAJA yang dibersihkan (titik yang dikembalikan tetap apa
    adanya — Kasa/RANSAC punya ketahanan sendiri): (1) titik yang
    jari-jarinya menyimpang >5% dari median dibuang — satu titik
    yang tertarik jauh ke dalam membuat takik dan MIC (jari-jari
    minimum) langsung runtuh (diuji 6 Des 2026: L08 bicubic 4x,
    satu titik 23 px ke dalam -> MIC -1,37 mm padahal Kasa +0,01);
    (2) celah sudut >5 derajat diisi interpolasi sepanjang busur
    (diuji: L11 bicubic 4x, celah 122 derajat -> tali busur memotong
    mask, MIC -3,03 mm). Kembalikan (mask, titik_terurut)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    mask_pts = pts
    if ccx is not None and ccy is not None and len(pts) > 2:
        ang = np.arctan2(pts[:, 1] - ccy, pts[:, 0] - ccx)
        order = np.argsort(ang)
        pts = pts[order]
        ang = ang[order]
        mask_pts = pts
        # (1) Buang pencilan jari-jari (untuk mask saja).
        r = np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy)
        r_med = float(np.median(r))
        if r_med > 0:
            keep = np.abs(r - r_med) <= 0.05 * r_med
            if int(keep.sum()) >= 90:
                mask_pts = pts[keep]
                ang = ang[keep]
                r = r[keep]
        # (2) Isi celah sudut > 5 derajat dengan interpolasi busur.
        if len(mask_pts) > 2:
            ang_ext = np.concatenate([ang, ang[:1] + 2 * np.pi])
            r_ext = np.concatenate([r, r[:1]])
            gaps = np.diff(ang_ext)
            fill_pts = []
            for i, gap in enumerate(gaps):
                if gap > math.radians(5.0):
                    n_fill = int(gap / math.radians(5.0))
                    for k in range(1, n_fill + 1):
                        a = ang_ext[i] + gap * k / (n_fill + 1)
                        rr = r_ext[i] + (r_ext[i + 1] - r_ext[i]) * k / (n_fill + 1)
                        fill_pts.append((ccx + rr * math.cos(a),
                                         ccy + rr * math.sin(a)))
            if fill_pts:
                all_pts = np.vstack([mask_pts, np.array(fill_pts)])
                all_ang = np.concatenate(
                    [ang, np.arctan2(np.array(fill_pts)[:, 1] - ccy,
                                     np.array(fill_pts)[:, 0] - ccx)])
                mask_pts = all_pts[np.argsort(all_ang)]
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [mask_pts.astype(np.int32)], 255)
    return mask, pts


def _canny_edge_data(crop, ccx, ccy, r_otsu, scale=1.0, params=None):
    """Bersama untuk canny-steger / canny-zernike: blur -> Canny
    (ambang di-scale 1/skala) -> piksel tepi yang jaraknya dari pusat
    crop di [0,5 .. 1,5]*r_otsu (buang tepi lubang tetangga di pinggir
    crop). Kembalikan (pts (N,2) float64, gx, gy, mag, blurred) atau
    None bila titik valid < 90."""
    p = _seg_params(params)
    kp = mic_kernel_params(scale, p["blur_k"], p["close_k"])
    blur = apply_blur(crop, kp["blur_k"], p["blur_type"])
    lo, hi = _canny_thresholds(scale)
    edges = cv2.Canny(blur, lo, hi)
    ys, xs = np.nonzero(edges)
    if len(xs) < 90:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    r = np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy)
    keep = (r >= 0.5 * r_otsu) & (r <= 1.5 * r_otsu)
    pts = pts[keep]
    if len(pts) < 90:
        return None
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return pts, gx, gy, mag, blur


def edge_canny_steger(crop, ccx, ccy, r_otsu, scale=1.0, params=None):
    """Tepi sub-pixel Canny-Steger (Cheng et al. 2025, shaft 3 µm):
    tiap piksel tepi Canny digeser ke sub-pixel dengan interpolasi
    parabola pada magnitudo gradien sepanjang arah gradien
    (puncak gradien = posisi tepi). Kembalikan (mask, points float)
    atau (None, None) bila titik valid < 90.
    Diuji 6 Des 2026, 4 foto: di bawah Otsu (MAE Kasa 0,094-0,189
    vs Otsu 0,059-0,119; lolos 2-7/11 vs 7-10/11) — parabola gradien
    bias ke luar pada tepi yang lebar/jenuh di foto posisi lama.
    Tetap disediakan sebagai varian eksperimen (perintah Eril)."""
    data = _canny_edge_data(crop, ccx, ccy, r_otsu, scale=scale,
                            params=params)
    if data is None:
        return None, None
    pts, gx, gy, mag, _blur = data
    gx_p = _bilinear(gx, pts[:, 0], pts[:, 1])
    gy_p = _bilinear(gy, pts[:, 0], pts[:, 1])
    gmag = np.hypot(gx_p, gy_p)
    ok = gmag > 1e-6
    pts, gx_p, gy_p, gmag = pts[ok], gx_p[ok], gy_p[ok], gmag[ok]
    if len(pts) < 90:
        return None, None
    dx, dy = gx_p / gmag, gy_p / gmag
    m_minus = _bilinear(mag, pts[:, 0] - dx, pts[:, 1] - dy)
    m0 = _bilinear(mag, pts[:, 0], pts[:, 1])
    m_plus = _bilinear(mag, pts[:, 0] + dx, pts[:, 1] + dy)
    denom = m_minus - 2.0 * m0 + m_plus
    off = np.zeros(len(pts))
    neg = denom < 0
    off[neg] = 0.5 * (m_minus[neg] - m_plus[neg]) / denom[neg]
    off = np.clip(off, -1.0, 1.0)
    sub = pts + off[:, None] * np.stack([dx, dy], axis=1)
    r = np.hypot(sub[:, 0] - ccx, sub[:, 1] - ccy)
    keep = (r >= 0.5 * r_otsu) & (r <= 1.5 * r_otsu)
    sub = sub[keep]
    if len(sub) < 90:
        return None, None
    mask, sub_sorted = _mask_from_points(crop.shape, sub, ccx, ccy)
    pts32 = sub_sorted.reshape(-1, 1, 2).astype(np.float32)
    return mask, pts32


# Grid unit-disk untuk momen Zernike (dihitung per ukuran jendela).
_ZGRID_CACHE = {}


def _zernike_grid(win):
    """Grid unit-disk untuk jendela win x win (win ganjil).
    Kembalikan (zx, zy, rho2, r, inside): koordinat x/y dan rho^2
    untuk piksel DI DALAM disk, r = jari-jari jendela (px),
    inside = mask boolean win x win. Cache per win."""
    if win in _ZGRID_CACHE:
        return _ZGRID_CACHE[win]
    r = (win - 1) / 2.0
    ys, xs = np.mgrid[0:win, 0:win]
    zx = (xs - r) / r
    zy = (ys - r) / r
    rho2 = zx ** 2 + zy ** 2
    inside = rho2 <= 1.0
    grid = (zx[inside], zy[inside], rho2[inside], r, inside)
    _ZGRID_CACHE[win] = grid
    return grid


def edge_canny_zernike(crop, ccx, ccy, r_otsu, scale=1.0, params=None):
    """Tepi sub-pixel Canny-Zernike PENUH (Du et al. 2026, lubang plat
    +/-0,05 mm; Ghosal & Mehrotra 1993): tiap piksel tepi Canny
    dihitung momen Zernike A11/A20 pada jendela 7x7 di citra blur.
    Untuk model tepi tangga: jarak tepi l = S20/|S11| dan sudut normal
    psi = atan2(Sy, Sx) dengan S11 = sum f*(x - i*y), S20 =
    sum f*(2*rho^2 - 1) pada disk satuan; titik tepi = pusat jendela
    + l*R*(cos psi, sin psi), R = 3 px. Kembalikan (mask, points
    float) atau (None, None) bila titik valid < 90.
    Diuji 6 Des 2026, 4 foto: setara Otsu di r3/f444 (MAE Kasa
    0,073-0,081, lolos 9-10/11) dan LEBIH BAIK dari Otsu di foto
    posisi lama (foto 45: 0,096/9-11 vs Otsu 0,119/7-11; foto 102:
    0,092/10-11 vs 0,117/7-11) — 4 foto saja, BUKAN vonis; run 600
    foto yang menentukan. Uji sintetis: tepi tangga di x=50,37
    terukur 50,55 (bias +0,18 px dari model tangga pada tepi yang
    di-blur). JANGAN dikacaukan dengan zernike-approx (aproksimasi
    puncak gradien radial — metode lain, label beda)."""
    data = _canny_edge_data(crop, ccx, ccy, r_otsu, scale=scale,
                            params=params)
    if data is None:
        return None, None
    pts, _gx, _gy, _mag, blur = data
    p = _seg_params(params)
    win = int(p["zernike_win"])
    if win % 2 == 0:
        win += 1
    win = max(3, win)
    zx_i, zy_i, zr2_i, zr, inside = _zernike_grid(win)
    half = win // 2
    h, w = blur.shape
    bf = blur.astype(np.float64)
    out = []
    for (x0, y0) in pts:
        xi, yi = int(round(x0)), int(round(y0))
        if xi < half or yi < half or xi + half >= w or yi + half >= h:
            continue
        patch = bf[yi - half:yi + half + 1, xi - half:xi + half + 1]
        if patch.shape != (win, win):
            continue
        pv = patch[inside]
        if pv.max() - pv.min() < 10.0:
            continue
        sx = float(np.sum(pv * zx_i))
        sy = float(np.sum(pv * zy_i))
        s20 = float(np.sum(pv * (2.0 * zr2_i - 1.0)))
        a11 = math.hypot(sx, sy)
        if a11 <= 1e-9:
            continue
        ell = s20 / a11
        if abs(ell) > 1.0:
            continue
        psi = math.atan2(sy, sx)
        out.append((xi + ell * zr * math.cos(psi),
                    yi + ell * zr * math.sin(psi)))
    if len(out) < 90:
        return None, None
    sub = np.array(out, dtype=np.float64)
    r = np.hypot(sub[:, 0] - ccx, sub[:, 1] - ccy)
    keep = (r >= 0.5 * r_otsu) & (r <= 1.5 * r_otsu)
    sub = sub[keep]
    if len(sub) < 90:
        return None, None
    mask, sub_sorted = _mask_from_points(crop.shape, sub, ccx, ccy)
    pts32 = sub_sorted.reshape(-1, 1, 2).astype(np.float32)
    return mask, pts32


def compute_edge(edge, crop, ccx, ccy, r_otsu, scale=1.0, params=None,
                 d_px_detect=None):
    """SATU titik panggil untuk semua metode tepi (dipakai measure_hole
    di sini dan ukur_satu_with_model.py — jangan duplikat dispatch).
    Kembalikan (mask, points, method_label):
      - mask: mask biner (atau None); points: kontur OpenCV, atau
        array float (N,1,2) untuk tepi sub-pixel — atau None bila gagal.
      - method_label: nama metode; bila metode sub-pixel gagal
        (mask/points None), label 'otsu (<edge>_fallback)' — kolom
        varian metode itu DIBIARKAN KOSONG (nilai Otsu sudah ada di
        kolom otsu; mengisinya akan membuat Otsu terhitung sebagai
        metode itu)."""
    p = _seg_params(params)
    if edge == "otsu":
        m, c = edge_otsu(crop, scale=scale, params=p)
        return m, c, "otsu"
    if edge == "canny":
        m, c = edge_canny(crop, expected_d_px=d_px_detect, scale=scale,
                          params=p)
        return m, c, "canny"
    if edge == "adaptive":
        m, c = edge_adaptive(crop, scale=scale, params=p)
        return m, c, "adaptive"
    if edge == "clahe-otsu":
        m, c = edge_clahe_otsu(crop, scale=scale, params=p)
        return m, c, "clahe-otsu"
    if edge in SUBPIXEL_EDGES:
        if r_otsu is None or not np.isfinite(r_otsu):
            return None, None, ""
        if edge == "zernike-approx":
            m, pts = edge_zernike_approx(crop, ccx, ccy, r_otsu)
        elif edge == "canny-steger":
            m, pts = edge_canny_steger(crop, ccx, ccy, r_otsu,
                                       scale=scale, params=p)
        else:  # canny-zernike
            m, pts = edge_canny_zernike(crop, ccx, ccy, r_otsu,
                                        scale=scale, params=p)
        if m is None:
            return None, None, "otsu (%s_fallback)" % edge
        return m, pts, edge
    raise ValueError("edge tidak dikenal: %s" % edge)


# ---------------------------------------------------------------------------
# PASANG (FITTING) — empat cara mengubah tepi menjadi diameter (px).
# ---------------------------------------------------------------------------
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


def fit_kasa(points):
    """Kasa: fitting lingkaran ALJABAR (Kasa algebraic LS) x^2+y^2+Dx+Ey+F=0
    pada titik tepi. Ini BUKAN least-squares geometris (jarak tegak lurus);
    labelnya "kasa", bukan "ls", supaya tidak disangka geometris."""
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


def fit_area(contour, mask=None, use_mask=False):
    """Area: diameter dari luas. Tepi berbasis mask (Otsu) memakai jumlah
    piksel mask; tepi berbasis kontur (Canny/zernike-approx) memakai contourArea."""
    if use_mask and mask is not None:
        area = float(cv2.countNonZero(mask))
    elif contour is not None:
        area = float(cv2.contourArea(contour))
    else:
        return None
    if not np.isfinite(area) or area <= 0:
        return None
    return 2.0 * float(math.sqrt(area / math.pi))


def _circle_3pts(p1, p2, p3):
    """Lingkaran lewat 3 titik (circumcircle). Kembalikan (cx, cy, r)
    atau None bila titik hampir segaris."""
    (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    ux = ((x1 ** 2 + y1 ** 2) * (y2 - y3) +
          (x2 ** 2 + y2 ** 2) * (y3 - y1) +
          (x3 ** 2 + y3 ** 2) * (y1 - y2)) / d
    uy = ((x1 ** 2 + y1 ** 2) * (x3 - x2) +
          (x2 ** 2 + y2 ** 2) * (x1 - x3) +
          (x3 ** 2 + y3 ** 2) * (x2 - x1)) / d
    r = math.hypot(x1 - ux, y1 - uy)
    if not np.isfinite(r) or r <= 0:
        return None
    return ux, uy, r


def fit_ransac(points, n_iter=200, thresh_px=1.0, seed=0):
    """RANSAC circle fit (3-point / circumcircle + refit Kasa).

    Cara kerja (ala VMS, tapi otomatis): acak triplet titik tepi,
    fit lingkaran lewat ketiganya (circumcircle), hitung berapa titik
    tepi yang cocok dengan lingkaran itu (inlier: jarak ke lingkaran
    <= thresh_px). Ulangi n_iter kali, ambil lingkaran dengan inlier
    terbanyak, lalu refit Kasa pakai inlier-nya saja supaya akurat.

    Kenapa ini ada: operator VMS klik 3 titik BAGUS di tepi (hindari
    bagian cacat) — RANSAC melakukan hal yang sama secara otomatis:
    triplet yang kena bagian cacat (mis. tepi utara L01 yang menjorok)
    punya inlier sedikit dan kalah; triplet yang bagus menang.
    Hasilnya rata-rata seperti Kasa (tahan satu arah cacat) TAPI
    tidak ikut kegedean sistematis seperti Kasa, karena titik outlier
    (termasuk yang bikin mask kegedean) dibuang.

    Deterministik: seed tetap (0) supaya foto yang sama selalu
    memberi hasil yang sama (reprodusibel, penting buat skripsi).

    Kembalikan diameter_px atau None bila gagal."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 3:
        return None
    rng = np.random.default_rng(seed)
    # Perkiraan jari-jari kasar (median jarak ke centroid) untuk
    # menolak lingkaran yang jelas tidak masuk akal.
    cen = pts.mean(axis=0)
    r_med = float(np.median(np.hypot(pts[:, 0] - cen[0],
                                     pts[:, 1] - cen[1])))
    if not np.isfinite(r_med) or r_med <= 0:
        return None
    best = None
    for _ in range(int(n_iter)):
        idx = rng.choice(n, 3, replace=False)
        c = _circle_3pts(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        if c is None:
            continue
        cx, cy, r = c
        if r < 0.3 * r_med or r > 3.0 * r_med:
            continue
        dist = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = int((dist <= thresh_px).sum())
        if best is None or inl > best[3]:
            best = (cx, cy, r, inl)
    if best is None:
        return None
    cx, cy, r, _n_inl = best
    # Refit Kasa pada inlier saja (standar RANSAC: perhalus model).
    dist = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    inl_pts = pts[dist <= thresh_px]
    if len(inl_pts) >= 3:
        try:
            d_refit = fit_kasa(inl_pts)
            if d_refit is not None and np.isfinite(d_refit) and d_refit > 0:
                return float(d_refit)
        except Exception:
            pass
    return 2.0 * float(r)


def contour_points(contour):
    """Kontur OpenCV -> array titik (N, 2) float32 untuk MCC/Kasa."""
    if contour is None:
        return None
    return np.asarray(contour, dtype=np.float32).reshape(-1, 2)


# ---------------------------------------------------------------------------
# SATU LUBANG — ukur semua metrik + semua varian dari satu crop.
# ---------------------------------------------------------------------------
def measure_hole(crop, ccx, ccy, gt_mm, mmpp_wplat, mmpp_bottom,
                 d_px_detect=None, seg_params=None, edges=None):
    """Kembalikan (row_dict, notes). row_dict berisi metrik citra + 70
    kolom varian (d_/err_); sel kosong ("") bila varian gagal. notes =
    daftar string untuk kolom errors. seg_params = dict parameter
    segmentasi (lihat default_seg_params); edges = daftar metode tepi
    yang dijalankan (default: semua EDGES)."""
    row = {}
    notes = []
    p = _seg_params(seg_params)
    run_edges = list(edges) if edges else list(EDGES)
    # --- metrik citra (butuh r_otsu dari mask Otsu) ---
    try:
        mask_otsu = segment_hole_mask(crop, scale=1.0, params=p)
        if mask_otsu is None:
            raise ValueError("mask Otsu kosong")
        r_otsu = math.sqrt(float(cv2.countNonZero(mask_otsu)) / math.pi)
        metrics = compute_image_metrics(crop, ccx, ccy, r_otsu, gt_mm,
                                        mmpp_wplat)
        for k, v in metrics.items():
            row[k] = v
    except Exception as exc:  # noqa: BLE001 — kegagalan metrik tidak fatal
        notes.append(f"image_metrics_failed:{exc}")
        for k in ("gray_crop", "r50_px", "esf_shift_vs_gt_px",
                  "esf_shift_vs_gt_mm", "esf_width_px", "plateau",
                  "plateau_bright", "dark_level", "edge_contrast", "sat_frac"):
            row[k] = ""
        mask_otsu = None
        r_otsu = float("nan")

    # --- tepi (satu dispatch compute_edge untuk semua metode) ---
    # Label metode tepi sub-pixel per lubang — terlihat di kolom output
    # method_<edge>, bukan cuma di notes. Bila ekstraksi sub-pixel gagal
    # dan jatuh ke Otsu, labelnya HARUS "otsu (<edge>_fallback)" dan
    # kolom varian metode itu DIBIARKAN KOSONG: nilai dari mask Otsu
    # sudah ada di kolom varian otsu, dan mengisinya ke kolom metode itu
    # akan membuat nilai Otsu terhitung sebagai metode itu.
    edges = {}
    for edge in run_edges:
        if edge not in EDGES:
            notes.append(f"edge_tidak_dikenal:{edge}")
            continue
        try:
            m, c, label = compute_edge(edge, crop, ccx, ccy, r_otsu,
                                       scale=1.0, params=p,
                                       d_px_detect=d_px_detect)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"edge_{edge}_failed:{exc}")
            m, c, label = None, None, ""
        edges[edge] = (m, c)
        if edge in SUBPIXEL_EDGES:
            row["method_" + edge.replace("-", "_")] = label
            if m is None and label.startswith("otsu ("):
                notes.append(f"{edge}_fallback_otsu")
            elif m is None:
                notes.append(f"edge_{edge}_failed:tanpa_fallback")
        elif m is None:
            notes.append(f"edge_{edge}_failed:tidak_ada_mask")

    # --- fitting x kalibrasi untuk tiap tepi ---
    for edge in run_edges:
        if edge not in EDGES:
            continue
        mask, cont = edges.get(edge, (None, None))
        pts = cont if edge in SUBPIXEL_EDGES else contour_points(cont)
        diameters = {}
        try:
            diameters["mic"] = fit_mic(mask) if mask is not None else None
        except Exception as exc:  # noqa: BLE001
            notes.append(f"fit_mic_{edge}_failed:{exc}")
            diameters["mic"] = None
        try:
            diameters["mcc"] = fit_mcc(pts) if pts is not None else None
        except Exception as exc:  # noqa: BLE001
            notes.append(f"fit_mcc_{edge}_failed:{exc}")
            diameters["mcc"] = None
        try:
            diameters["kasa"] = fit_kasa(pts) if pts is not None else None
        except Exception as exc:  # noqa: BLE001
            notes.append(f"fit_kasa_{edge}_failed:{exc}")
            diameters["kasa"] = None
        try:
            diameters["ransac"] = (fit_ransac(pts)
                                   if pts is not None else None)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"fit_ransac_{edge}_failed:{exc}")
            diameters["ransac"] = None
        try:
            diameters["area"] = (fit_area(cont, mask, use_mask=(edge == "otsu"))
                                 if (cont is not None or mask is not None)
                                 else None)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"fit_area_{edge}_failed:{exc}")
            diameters["area"] = None
        for fit in FITS:
            d_px = diameters.get(fit)
            # Penjaga kewajaran: diameter hasil fitting harus dalam
            # [0,5x .. 1,5x] diameter terdeteksi; di luar itu dianggap
            # tepi salah (mis. fragmen busur Canny), bukan pengukuran.
            if (d_px is not None and d_px_detect
                    and not (0.5 * d_px_detect <= d_px <= 1.5 * d_px_detect)):
                notes.append(f"implausible_{fit}_{edge}:{d_px:.1f}px")
                d_px = None
            for calib, mmpp in (("wplat", mmpp_wplat),
                                ("bottom", mmpp_bottom)):
                col_d = f"d_{fit}_{edge}_{calib}_mm"
                col_e = f"err_{fit}_{edge}_{calib}_mm"
                if d_px is None or not np.isfinite(d_px) or d_px <= 0:
                    row[col_d] = ""
                    row[col_e] = ""
                else:
                    d_mm = float(d_px) * mmpp
                    row[col_d] = d_mm
                    row[col_e] = d_mm - gt_mm
    return row, notes

# ---------------------------------------------------------------------------
# SATU FOTO + MAIN
# ---------------------------------------------------------------------------
BASE_COLUMNS = ["photo_file", "focus", "contrast", "saturation", "exposure",
                "brightness", "repeat", "resolution", "width_px",
                "gray_frame", "hole_id", "gt_mm", "cx", "cy", "d_px_detect",
                "gray_crop", "r50_px",
                # Diagnostik SKOR saja (mengandung GT, BUKAN prediktor):
                "esf_shift_vs_gt_px", "esf_shift_vs_gt_mm",
                "esf_width_px", "plateau", "plateau_bright", "dark_level",
                "edge_contrast", "sat_frac", "method_zernike_approx",
                "method_canny_steger", "method_canny_zernike"]
VARIANT_COLUMNS = []
for _edge in EDGES:
    for _fit in FITS:
        for _calib in CALIBS:
            VARIANT_COLUMNS.append(f"d_{_fit}_{_edge}_{_calib}_mm")
            VARIANT_COLUMNS.append(f"err_{_fit}_{_edge}_{_calib}_mm")
FIELDNAMES = BASE_COLUMNS + VARIANT_COLUMNS + ["pass_mic_otsu_wplat",
                                               "errors"]

IMAGE_METRIC_KEYS = ("gray_crop", "r50_px", "esf_shift_vs_gt_px",
                     "esf_shift_vs_gt_mm", "esf_width_px", "plateau",
                     "plateau_bright", "dark_level", "edge_contrast",
                     "sat_frac", "method_zernike_approx",
                     "method_canny_steger", "method_canny_zernike")


def empty_row(photo_file, settings, gray_frame, lid, resolution="",
              width_px=""):
    """Baris 11-lubang saat deteksi/validasi gagal: sel ukur kosong."""
    row = {c: "" for c in FIELDNAMES}
    row.update({"photo_file": photo_file, "focus": settings["focus"],
                "contrast": settings["contrast"],
                "saturation": settings["saturation"],
                "exposure": settings["exposure"],
                "brightness": settings.get("brightness", ""),
                "repeat": settings.get("repeat", ""),
                "resolution": resolution, "width_px": width_px,
                "gray_frame": gray_frame, "hole_id": lid,
                "gt_mm": GT_VMS[lid]})
    return row


def process_photo(path, crops_dir=None, mmpp_wplat_4k=None,
                  mmpp_bottom_4k=None, seg_params=None, edges=None):
    """Satu foto -> (rows, n_detected, error_note). Tidak pernah raise:
    kegagalan apa pun menghasilkan 11 baris kosong + catatan errors.

    mmpp_wplat_4k / mmpp_bottom_4k: override kalib acuan lebar 4K
    (mis. 0.08162 untuk 4L, dari calib.py); bila None, pakai kalib 10L.
    seg_params / edges: teruskan ke measure_hole (parameter segmentasi
    + subset metode tepi; default = baseline warisan, semua edge)."""
    photo_file = os.path.basename(path)
    settings = parse_filename(photo_file)
    try:
        img = cv2.imread(path)
        if img is None:
            rows = [empty_row(photo_file, settings, "", lid,
                              resolution=resolve_resolution(photo_file))
                    for lid in LIDS]
            for r in rows:
                r["errors"] = "detection_failed:tidak_bisa_baca_foto"
            return rows, 0, "tidak_bisa_baca_foto"
        h, w = img.shape[:2]
        # Resolusi + mm/px mengikuti LEBAR CITRA AKTUAL — jangan pernah
        # asumsi 4K. mm/px 4K diskalakan 3840/lebar (mis. 1080p -> 2x).
        resolution = resolve_resolution(photo_file, w, h)
        width_px = int(w)
        scale = w / 3840.0
        base_wplat = (mmpp_wplat_4k if mmpp_wplat_4k is not None
                      else MMPP_W_PLAT_4K)
        base_bottom = (mmpp_bottom_4k if mmpp_bottom_4k is not None
                       else MMPP_BOTTOM_4K)
        mmpp_wplat = base_wplat * 3840.0 / w
        mmpp_bottom = base_bottom * 3840.0 / w
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_frame = float(gray.mean())
        ref_centers = [(REF_CENTERS[l][0] * scale, REF_CENTERS[l][1] * scale)
                       for l in LIDS]

        # --- deteksi: dark -> full_frame -> plate_roi ---
        holes, det_info = detect_holes_dark(img)
        method = "dark"
        if len(holes) < 11:
            holes = detect_holes_full_frame(img)
            method = "full_frame"
        if len(holes) < 11:
            det = detect_plate_and_holes(img)
            holes = det.get("holes", [])
            method = "plate_roi"
        n_detected = len(holes)
        if n_detected < 11:
            err = (f"detection_failed:metode={method} "
                   f"terdeteksi={n_detected}/11 info={det_info}")
            rows = [empty_row(photo_file, settings, gray_frame, lid,
                              resolution=resolution, width_px=width_px)
                    for lid in LIDS]
            for r in rows:
                r["errors"] = err
            return rows, n_detected, err

        # --- pattern-match 11/11 vs acuan ---
        live = [tuple(hole["center"]) for hole in holes]
        pat = match_hole_pattern(ref_centers, live)
        if pat is None or pat["inliers"] != 11:
            err = ("detection_failed:pattern_match_inliers="
                   f"{pat['inliers'] if pat else 0}/11")
            rows = [empty_row(photo_file, settings, gray_frame, lid,
                              resolution=resolution, width_px=width_px)
                    for lid in LIDS]
            for r in rows:
                r["errors"] = err
            return rows, n_detected, err

        # DIHAPUS (Eril, 5 Des 2026 — aturan "mati la"): cross-check urutan
        # diameter vs GT (rank_live / rank_gt) yang dulu menolak foto bila
        # urutan diameter terdeteksi tidak sama dengan urutan GT. Itu
        # memakai GT untuk menerima/menolak foto — dilarang. ID lubang
        # hanya dari geometri/posisi (pattern-match di atas); setiap foto
        # yang pattern-match-nya 11/11 DIUKUR, semua 11 baris diisi,
        # walau diameternya tampak aneh — diameter aneh itu DATA, bukan
        # alasan menolak foto.

        # --- ukur tiap lubang ---
        rows = []
        for i, lid in enumerate(LIDS):
            hole = holes[pat["mapping"][i]]
            cx, cy = (float(hole["center"][0]), float(hole["center"][1]))
            d_px_detect = 2.0 * float(hole["radius"])
            gt = GT_VMS[lid]
            base = {"photo_file": photo_file, "focus": settings["focus"],
                    "contrast": settings["contrast"],
                    "saturation": settings["saturation"],
                    "exposure": settings["exposure"],
                    "brightness": settings.get("brightness", ""),
                    "repeat": settings.get("repeat", ""),
                    "resolution": resolution, "width_px": width_px,
                    "gray_frame": gray_frame, "hole_id": lid, "gt_mm": gt,
                    "cx": round(cx, 2), "cy": round(cy, 2),
                    "d_px_detect": round(d_px_detect, 2)}
            try:
                side = int(round(CROP_FACTOR * d_px_detect))
                x0 = int(round(cx - side / 2))
                y0 = int(round(cy - side / 2))
                x0c, y0c = max(0, x0), max(0, y0)
                x1c = min(gray.shape[1], x0 + side)
                y1c = min(gray.shape[0], y0 + side)
                crop = gray[y0c:y1c, x0c:x1c]
                if crop.size == 0:
                    raise ValueError("crop kosong")
                if crops_dir:
                    stem = os.path.splitext(photo_file)[0]
                    cv2.imwrite(os.path.join(crops_dir, f"{stem}_{lid}.png"),
                                crop)
                ccx, ccy = cx - x0c, cy - y0c
                hole_row, notes = measure_hole(crop, ccx, ccy, gt,
                                               mmpp_wplat, mmpp_bottom,
                                               d_px_detect=d_px_detect,
                                               seg_params=seg_params,
                                               edges=edges)
                base.update(hole_row)
                # pass MIC/Otsu/wplat lawan toleransi
                d_mic = hole_row.get("d_mic_otsu_wplat_mm", "")
                if d_mic == "" or not np.isfinite(d_mic):
                    base["pass_mic_otsu_wplat"] = ""
                else:
                    base["pass_mic_otsu_wplat"] = (
                        1 if abs(float(d_mic) - gt) <= tol(gt) else 0)
                base["errors"] = ";".join(notes)
            except Exception as exc:  # noqa: BLE001 — lubang gagal, lanjut
                for k in IMAGE_METRIC_KEYS:
                    base.setdefault(k, "")
                for c in VARIANT_COLUMNS:
                    base.setdefault(c, "")
                base["pass_mic_otsu_wplat"] = ""
                base["errors"] = f"hole_failed:{exc}"
            # Pastikan semua kolom ada (sel kosong bila belum terisi).
            for c in FIELDNAMES:
                base.setdefault(c, "")
            rows.append(base)
        return rows, n_detected, ""
    except Exception as exc:  # noqa: BLE001 — foto gagal total, tetap 11 baris
        rows = [empty_row(photo_file, settings, "", lid,
                          resolution=resolve_resolution(photo_file))
                for lid in LIDS]
        for r in rows:
            r["errors"] = f"detection_failed:exception:{exc}"
        return rows, 0, f"exception:{exc}"


def _fmt(value):
    """Format sel CSV: float -> 4 desimal; NaN/None -> kosong."""
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.4f}"
    return value


def resolve_output_path(output, overwrite):
    """Tentukan path output akhir. TIDAK PERNAH menimpa diam-diam: bila
    file sudah ada dan --overwrite tidak dipakai, beri akhiran stempel
    waktu (eda_measurements_YYYYMMDD_HHMMSS.csv). Kembalikan
    (path_akhir, ditambah_stempel_waktu_bool)."""
    if overwrite or not os.path.exists(output):
        return output, False
    stem, ext = os.path.splitext(output)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = f"{stem}_{stamp}{ext}"
    n = 1
    while os.path.exists(candidate):
        candidate = f"{stem}_{stamp}_{n}{ext}"
        n += 1
    return candidate, True


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Ukur EDA per foto per lubang (11 lubang x 30 varian "
                    "metode) dari folder foto plat. Satu baris per "
                    "(foto, lubang). GT VMS hanya untuk skor.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=ALL_IN_EPILOG)
    ap.add_argument("photo_dir", nargs="?", default=None,
                    help="folder berisi foto plat (.png/.jpg); bila tidak "
                         "diisi, pakai folder default mode ALL-IN "
                         "(lihat epilog --help)")
    ap.add_argument("--output", default=None,
                    help="path CSV output (default: eda_measurements.csv "
                         "di sebelah script ini). Bila file sudah ada, "
                         "output TIDAK ditimpa: diberi akhiran stempel "
                         "waktu, kecuali --overwrite dipakai")
    ap.add_argument("--overwrite", action="store_true",
                    help="izinkan menimpa file output yang sudah ada; "
                         "tanpa flag ini, file yang sudah ada tidak "
                         "pernah ditimpa — output diberi akhiran stempel "
                         "waktu (mis. eda_measurements_20261205_013000.csv)")
    ap.add_argument("--limit", type=int, default=None,
                    help="maksimal jumlah foto (untuk testing)")
    ap.add_argument("--crops-dir", default=None,
                    help="bila diisi, simpan crop tiap lubang sebagai "
                         "{stem}_{lid}.png di folder ini (default: OFF)")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    ap.add_argument("--mm-px", type=float, default=None,
                    help="mm/px kalibrasi w_plat (acuan lebar 4K) untuk "
                         "semua foto, mis. 0.08162 untuk 4L (dari "
                         "calib.py); default: 0.11592 (kalib 10L)")
    ap.add_argument("--mm-px-bottom", type=float, default=None,
                    help="mm/px kalibrasi bottom (acuan lebar 4K); "
                         "default: 0.11607 (kalib 10L)")
    ap.add_argument("--blur-k", type=int, default=5,
                    help="kernel blur baseline (skala 1, default 5; "
                         "di-scale otomatis: 5 -> 21 di skala 4)")
    ap.add_argument("--close-k", type=int, default=5,
                    help="kernel MORPH_CLOSE baseline (skala 1, default 5; "
                         "di-scale otomatis seperti blur)")
    ap.add_argument("--blur-type", default="gaussian",
                    choices=["gaussian", "bilateral"],
                    help="jenis blur sebelum threshold/tepi (default: "
                         "gaussian; bilateral = edge-preserving, "
                         "Cheng et al. 2025)")
    ap.add_argument("--edge", nargs="+", default=None,
                    choices=EDGES,
                    help="metode tepi yang dijalankan (default: semua "
                         "7: otsu canny zernike-approx adaptive clahe-otsu "
                         "canny-steger canny-zernike)")
    ap.add_argument("--adaptive-block", type=int, default=101,
                    help="blockSize adaptive threshold (ganjil, default "
                         "101; dijepit ke ukuran crop)")
    ap.add_argument("--adaptive-c", type=float, default=5,
                    help="konstanta C adaptive threshold (default 5)")
    ap.add_argument("--clahe-clip", type=float, default=2.0,
                    help="clipLimit CLAHE (default 2.0)")
    args = ap.parse_args(argv)
    def _alarm(title, msg):
        if args.alarm and send_alarm is not None:
            send_alarm(title, msg)

    # Mode ALL-IN: tanpa argumen, resolve folder foto default berurutan.
    photo_dir = args.photo_dir or resolve_default_photo_dir()
    if photo_dir is None:
        print("ERROR: tidak ada folder foto default yang ditemukan.",
              file=sys.stderr)
        print("Folder yang dicoba (berurutan):", file=sys.stderr)
        for cand in DEFAULT_PHOTO_DIRS:
            print(f"  - {cand}", file=sys.stderr)
        print("Jalankan dengan folder foto sebagai argumen, contoh:",
              file=sys.stderr)
        print("  python measure_eda.py D:/captures", file=sys.stderr)
        _alarm("Ukur EDA dibatalkan", "Tidak ada folder foto.")
        return 2
    if args.photo_dir is None:
        print(f"Mode ALL-IN: folder foto default dipakai: {photo_dir}",
              flush=True)
    if not os.path.isdir(photo_dir):
        print(f"ERROR: folder tidak ada: {photo_dir}", file=sys.stderr)
        _alarm("Ukur EDA dibatalkan", "Folder foto tidak ada.")
        return 2
    output = args.output
    if output is None:
        output = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "eda_measurements.csv")
    output, stamped = resolve_output_path(output, args.overwrite)
    if stamped:
        print(f"Output sudah ada: diberi akhiran stempel waktu -> {output}",
              flush=True)
    crops_dir = args.crops_dir
    if crops_dir:
        os.makedirs(crops_dir, exist_ok=True)

    files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"):
        files.extend(glob.glob(os.path.join(photo_dir, ext)))
    files = sorted(set(files))
    if args.limit is not None:
        files = files[:args.limit]
    print(f"foto ditemukan: {len(files)} | output: {output}", flush=True)
    base_wplat = args.mm_px if args.mm_px is not None else MMPP_W_PLAT_4K
    base_bottom = (args.mm_px_bottom if args.mm_px_bottom is not None
                   else MMPP_BOTTOM_4K)
    print(f"mm/px w_plat (acuan 4K) = {base_wplat:.5f}"
          + ("  (override --mm-px)" if args.mm_px is not None
             else "  (default 10L)"), flush=True)
    print(f"mm/px bottom (acuan 4K) = {base_bottom:.5f}"
          + ("  (override --mm-px-bottom)" if args.mm_px_bottom is not None
             else "  (default 10L)"), flush=True)
    seg_params = {"blur_k": args.blur_k, "close_k": args.close_k,
                  "blur_type": args.blur_type,
                  "adaptive_block": args.adaptive_block,
                  "adaptive_c": args.adaptive_c,
                  "clahe_clip": args.clahe_clip}
    run_edges = list(args.edge) if args.edge else list(EDGES)
    print(f"segmentasi: blur {args.blur_type} {args.blur_k} | close "
          f"{args.close_k} | adaptive block {args.adaptive_block} "
          f"C {args.adaptive_c} | clahe clip {args.clahe_clip} | "
          f"edge {','.join(run_edges)}", flush=True)

    total_rows = 0
    failed_photos = 0
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        f.flush()
        for idx, path in enumerate(files, start=1):
            try:
                rows, n_detected, err = process_photo(
                    path, crops_dir, args.mm_px, args.mm_px_bottom,
                    seg_params=seg_params, edges=run_edges)
            except Exception as exc:  # noqa: BLE001 — jangan pernah mati
                rows = [empty_row(os.path.basename(path),
                                  parse_filename(os.path.basename(path)),
                                  "", lid,
                                  resolution=resolve_resolution(
                                      os.path.basename(path)))
                        for lid in LIDS]
                for r in rows:
                    r["errors"] = f"detection_failed:exception_luar:{exc}"
                n_detected, err = 0, f"exception_luar:{exc}"
            for row in rows:
                writer.writerow({c: _fmt(row.get(c, "")) for c in FIELDNAMES})
            f.flush()  # tulis bertahap: crash tidak menghilangkan foto ini
            total_rows += len(rows)
            if err:
                failed_photos += 1
            print(f"[{idx}/{len(files)}] {os.path.basename(path)} "
                  f"terdeteksi={n_detected}/11"
                  + (f"  ERROR: {err}" if err else ""), flush=True)

    print(f"\nSELESAI: foto={len(files)} baris={total_rows} "
          f"foto_gagal={failed_photos}", flush=True)
    print(f"CSV: {output}", flush=True)
    _alarm("Ukur EDA selesai",
           f"Foto: {len(files)} | baris: {total_rows} | gagal: {failed_photos}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
