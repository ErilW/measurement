#!/usr/bin/env python3
"""Ukur SATU foto plat dengan SATU atau SEMUA model SR.

Tujuan (perintah Eril, 5 Des 2026): foto RAW yang lolos 9/11 di setting
terbaik (e-7/f442/sat0/c33, 4K, 10L) dicoba dengan SR — apakah SR
menaikkan 9/11 jadi 11/11, mempertahankannya, atau malah merusaknya?
Dua lubang yang gagal stabil di RAW adalah L03 (+0,059 lawan toleransi
+-0,05) dan L09 (-0,16 lawan toleransi +-0,10).

Model (semua SR x4): RAW (tanpa SR), Bicubic (cv2), EDSR, HAT,
Real-ESRGAN. SR di-upscale per CROP lubang (bukan foto utuh) lalu
diukur dengan pipeline MIC_PY yang SAMA dengan ukur_satu_foto.py.
Kalibrasi mm/px dari lebar foto (w_plat 10L): 4K 0,11592; 2K 0,17388;
1080 0,23184; 720 0,34776. Untuk gambar x4, kernel ukur di-scale
dengan faktor 4 (blur/close 21, min-area 480) dan mm/px dibagi 4.

Jalur SR (urutan coba per model):
  1. UI skripsi core/sr_engine (runner.run_engine_batch) — kode app
     sendiri. Butuh internet saat pertama kali (repo + bobot diunduh
     ke sr_work). EDSR UI kemungkinan gagal (server SNU mati sejak
     27 Nov 2026) lalu jatuh ke fallback.
  2. Fallback skripsi-clean src/models.py (EDSR baseline, HAT-S,
     Real-ESRGAN; bobot lokal di data/models, weights_only=True).
  3. Bila keduanya gagal: model di-SKIP dengan pesan jelas, model
     lain tetap jalan. TIDAK PERNAH crash satu run gara-gara satu model.

CATATAN: aturan .pth (dilarang load di VM, 27 Nov 2026) TIDAK berlaku
di sini — script ini jalan di LAPTOP Eril, dan bobot .pth yang dimuat
adalah bobot resmi terverifikasi SHA milik Eril sendiri. Di VM script
ini hanya diuji jalur RAW + Bicubic (tanpa .pth).

ATURAN MENGIKAT:
  - GT penilaian HANYA GT baru VMS (SmartScope PT XYZ). GT penggaris
    lama TIDAK dipakai. GT hanya untuk PENILAIAN (bias/lolos) setelah
    pengukuran — TIDAK PERNAH untuk koreksi hasil, seleksi foto/model,
    atau penghentian. TIDAK ADA scale2, scale3, atau koreksi yang
    difit ke GT dengan nama apa pun.
  - Identitas lubang HANYA dari pattern-match geometri (posisi),
    TANPA cross-check urutan diameter lawan GT (cross-check itu dulu
    ada di ukur_satu_foto.py dan menolak foto — dihapus di sini,
    mengikuti perbaikan paket EDA 5 Des 2026).
  - Toleransi: GT < 5 mm -> +-0,05; 5-10 mm -> +-0,1; GT > 10 mm -> +-0,2.

CARA JALAN (di laptop Eril, folder repo D:\\skripsi):
  python ukur_satu_with_model.py --input D:\\captures\\1002_4K_f462_c255_s255_e-7_r1.png
      -> semua model (RAW, Bicubic, EDSR, HAT, Real-ESRGAN)
  python ukur_satu_with_model.py --input foto.png --model edsr
      -> hanya EDSR (pilihan: raw, bicubic, edsr, hat, realesrgan, all)
  python ukur_satu_with_model.py --input foto.png --output hasil.csv
      -> hasil ditambah (append) ke hasil.csv; tanpa --output, CSV
         dibuat di samping foto (<nama-foto>_hasil.csv).
  Loop 113 foto 9/11 (daftar di foto_9per11.txt):
      for /f %f in (foto_9per11.txt) do python ukur_satu_with_model.py --input D:\\captures\\%f --output hasil_9per11.csv

Butuh: python3, opencv-python (cv2), numpy. SR butuh torch (+ bobot).
Tanpa torch/bobot, RAW + Bicubic tetap jalan dan SR di-skip jelas.
"""
import argparse
import csv
import gc
import itertools
import math
import os
import sys
import tempfile
import time

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# KONFIG
# ---------------------------------------------------------------------------
LIDS = [f"L{i:02d}" for i in range(1, 12)]
GT_VMS = {"L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
          "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
          "L09": 5.163, "L10": 8.157, "L11": 12.089}
REF_CENTERS = {"L01": (2117, 602), "L02": (1461, 617), "L03": (1736, 710),
               "L04": (1967, 755), "L05": (1704, 902), "L06": (2175, 958),
               "L07": (1473, 991), "L08": (1907, 1043), "L09": (1688, 1300),
               "L10": (1439, 1324), "L11": (2137, 1339)}
MMPP_W_PLAT_4K = 0.11591877043247223  # kalib dengan plat, 10L, 4K
CROP_FACTOR = 3.1
SR_SCALE = 4
MODELS_ALL = ["raw", "bicubic", "edsr", "hat", "realesrgan"]
# Nama file bobot UI engine di dalam work dir (dipakai --offline).
# EDSR: engine (edsr_script.py) menyimpan bobot sebagai EDSR_x4.pt
# (unduhan SNU edsr_x4-4f62e9ef.pt diekstrak jadi EDSR_x4.pt).
UI_WEIGHT_FILES = {"edsr": "EDSR_x4.pt",
                   "hat": "HAT_SRx4_ImageNet-pretrain.pth",
                   "realesrgan": "RealESRGAN_x4plus.pth"}
# Tier skripsi-clean untuk fallback.
CLEAN_TIERS = {"edsr": ("EDSR", "baseline"),
               "hat": ("HAT", "S"),
               "realesrgan": ("Real-ESRGAN", "")}
CSV_COLUMNS = ["photo_file", "model", "scale", "hole_id", "d_mm", "gt_mm",
               "err_mm", "pass", "bias", "mae", "sd", "maxae", "lolos",
               "lolos_raw", "delta_lolos", "status", "seconds",
               # BARU (7 Des 2026, perintah Eril): waktu inference SR per
               # foto (upscale_s) dan per lubang (upscale_s_per_hole =
               # upscale_s / jumlah crop). Diisi untuk model SR; RAW/Bicubic
               # kosong (tidak ada inference model).
               "upscale_s", "upscale_s_per_hole", "catatan",
               "gpu_name", "gpu_mem_used_MB", "gpu_mem_total_MB",
               "gpu_util_pct", "cpu_pct", "ram_used_MB", "ram_total_MB",
               "proc_rss_MB",
               # Metrik citra per lubang (sama seperti CSV sweep v2
               # measure_eda.py, dihitung PADA gambar yang diukur —
               # untuk model SR berarti pada gambar hasil SR).
               # px dilaporkan dalam px gambar ASLI (dibagi scale).
               "gray_crop", "plateau", "dark_level", "edge_contrast",
               "esf_width_px", "r50_px", "sat_frac", "d_px_detect",
               "esf_shift_vs_gt_px", "esf_shift_vs_gt_mm",
               # BARU (6 Des 2026): asimetri tepi — sebaran r50 antar
               # 8 arah. L01 di posisi baru: spread 4,6-5,1 px
               # (0,55-0,62 mm) vs lubang lain <1,8 px — tepi utara
               # L01 tertarik ke dalam, MIC (inscribed circle) ikut
               # mengecil. Metrik ini yang menjelaskan kenapa L01
               # gagal sementara L06 (plateau drop mirip) lolos.
               "r50_spread_px", "r50_spread_mm",
               # BARU (6 Des 2026): fit Kasa + RANSAC per lubang.
               # Alasan (Eril): "kita ga tau raw and sr sama ga
               # pemilihan tepi nya works best" — jadi SEMUA fit
               # diukur berdampingan, tidak ada yang dibatasi atau
               # dipilih duluan. Kolom lolos_*/mae_*/bias_* diisi di
               # baris RINGKASAN saja.
               "d_mm_kasa", "err_mm_kasa", "d_mm_ransac", "err_mm_ransac",
               "bias_kasa", "mae_kasa", "lolos_kasa",
               "bias_ransac", "mae_ransac", "lolos_ransac",
               # BARU (6 Des 2026): parameter segmentasi/tepi per run
               # (sweep_segmentasi_sr.py) — supaya satu CSV bisa
               # menampung banyak config tanpa tertukar.
               "edge", "blur_type", "blur_k", "close_k",
               "adaptive_block", "adaptive_c", "clahe_clip"]


def _seg_params_from_args(args):
    """Dict parameter segmentasi dari CLI args (default baseline)."""
    return {"blur_k": int(getattr(args, "blur_k", 5)),
            "close_k": int(getattr(args, "close_k", 5)),
            "blur_type": getattr(args, "blur_type", "gaussian"),
            "adaptive_block": int(getattr(args, "adaptive_block", 101)),
            "adaptive_c": float(getattr(args, "adaptive_c", 5)),
            "clahe_clip": float(getattr(args, "clahe_clip", 2.0))}


def _seg_row(edge, seg_params):
    """Kolom CSV parameter segmentasi untuk satu run."""
    p = default_seg_params() if seg_params is None else seg_params
    return {"edge": edge or "otsu",
            "blur_type": p.get("blur_type", "gaussian"),
            "blur_k": p.get("blur_k", 5),
            "close_k": p.get("close_k", 5),
            "adaptive_block": p.get("adaptive_block", 101),
            "adaptive_c": p.get("adaptive_c", 5),
            "clahe_clip": p.get("clahe_clip", 2.0)}


# ---------------------------------------------------------------------------
# Resource snapshot — CPU / GPU / RAM (Eril, 6 Des 2026)
# Log pemakaian resource dicatat per model di CSV (kolom gpu_*, cpu_pct,
# ram_*, proc_rss_MB) dan diprint ke console, supaya kelihatan apakah
# model jalan di GPU atau jatuh ke CPU, dan berapa RAM/VRAM yang dipakai.
# Semua pembacaan defensif (try/except): bila psutil/torch/nvidia-smi
# tidak ada, kolom diisi "" dan script tetap jalan.
# ---------------------------------------------------------------------------
def _nvidia_smi_query():
    """Baca GPU lewat nvidia-smi (tanpa torch). Kembalikan dict atau {}."""
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15)
        if out.returncode != 0 or not out.stdout.strip():
            return {}
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 4:
            return {}
        return {"gpu_name": parts[0],
                "gpu_mem_used_MB": float(parts[1]),
                "gpu_mem_total_MB": float(parts[2]),
                "gpu_util_pct": float(parts[3])}
    except Exception:
        return {}


def resource_snapshot():
    """Snapshot CPU/GPU/RAM saat ini. Kembalikan dict string/angka
    ("" bila tidak bisa dibaca). Tidak pernah raise."""
    res = {"gpu_name": "", "gpu_mem_used_MB": "", "gpu_mem_total_MB": "",
           "gpu_util_pct": "", "cpu_pct": "", "ram_used_MB": "",
           "ram_total_MB": "", "proc_rss_MB": ""}
    # --- GPU: torch dulu (paling akurat untuk VRAM proses ini) ---
    try:
        import torch
        if torch.cuda.is_available():
            try:
                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                res["gpu_name"] = props.name
                res["gpu_mem_total_MB"] = round(
                    props.total_memory / 1048576.0, 1)
                # VRAM yang dipakai proses ini (allocated + reserved).
                res["gpu_mem_used_MB"] = round(
                    torch.cuda.memory_reserved(idx) / 1048576.0, 1)
            except Exception:
                pass
    except Exception:
        pass
    # --- GPU: nvidia-smi sebagai pelengkap/pengganti torch ---
    smi = _nvidia_smi_query()
    if smi:
        if not res["gpu_name"]:
            res["gpu_name"] = smi.get("gpu_name", "")
        if not res["gpu_mem_total_MB"]:
            res["gpu_mem_total_MB"] = smi.get("gpu_mem_total_MB", "")
        # nvidia-smi = VRAM total GPU (semua proses); pakai itu bila
        # torch tidak memberi angka.
        if not res["gpu_mem_used_MB"]:
            res["gpu_mem_used_MB"] = smi.get("gpu_mem_used_MB", "")
        if not res["gpu_util_pct"]:
            res["gpu_util_pct"] = smi.get("gpu_util_pct", "")
    # --- CPU + RAM: psutil bila ada ---
    try:
        import psutil
        try:
            res["cpu_pct"] = round(psutil.cpu_percent(interval=0.1), 1)
        except Exception:
            pass
        try:
            vm = psutil.virtual_memory()
            res["ram_used_MB"] = round(
                (vm.total - vm.available) / 1048576.0, 1)
            res["ram_total_MB"] = round(vm.total / 1048576.0, 1)
        except Exception:
            pass
        try:
            res["proc_rss_MB"] = round(
                psutil.Process(os.getpid()).memory_info().rss / 1048576.0, 1)
        except Exception:
            pass
    except Exception:
        pass
    return res


def print_resource_check():
    """Cek GPU/CPU/RAM di awal run (Eril: 'check gpu juga'). Print
    ringkas ke console; tidak menghentikan run bila GPU tidak ada."""
    res = resource_snapshot()
    if res["gpu_name"]:
        print(f"GPU: {res['gpu_name']} | VRAM total "
              f"{res['gpu_mem_total_MB']} MB | terpakai "
              f"{res['gpu_mem_used_MB']} MB | util "
              f"{res['gpu_util_pct']}%")
    else:
        print("GPU: TIDAK TERDETEKSI (torch.cuda / nvidia-smi tidak ada) — "
              "model SR akan jatuh ke CPU (lambat) atau di-skip.")
    if res["ram_total_MB"]:
        print(f"RAM: total {res['ram_total_MB']} MB | terpakai "
              f"{res['ram_used_MB']} MB | proses ini "
              f"{res['proc_rss_MB']} MB | CPU {res['cpu_pct']}%")
    else:
        print("RAM/CPU: psutil tidak ada — install 'pip install psutil' "
              "supaya log RAM/CPU terisi.")
    return res


def _res_str(res, key):
    """Nilai resource untuk CSV (string, '' bila kosong)."""
    if not res:
        return ""
    v = res.get(key, "")
    return "" if v == "" or v is None else str(v)


def _print_res_line(model, res):
    """Satu baris resource per model ke console (masuk log)."""
    if not res:
        return
    parts = []
    if res.get("gpu_name"):
        parts.append(f"GPU {res['gpu_name']} "
                     f"{res['gpu_mem_used_MB']}/{res['gpu_mem_total_MB']} MB"
                     + (f" util {res['gpu_util_pct']}%" if res.get("gpu_util_pct") else ""))
    if res.get("ram_total_MB"):
        parts.append(f"RAM {res['ram_used_MB']}/{res['ram_total_MB']} MB")
    if res.get("cpu_pct"):
        parts.append(f"CPU {res['cpu_pct']}%")
    if res.get("proc_rss_MB"):
        parts.append(f"proses {res['proc_rss_MB']} MB")
    if parts:
        print(f"  [resource {model.upper()}] " + " | ".join(parts))


# ---------------------------------------------------------------------------
# Fungsi ukur — disalin persis dari ukur_satu_foto.py (tes terang 10L,
# 4 Des 2026) supaya hasil RAW/Bicubic identik. Satu-satunya yang
# sengaja TIDAK disalin: cross-check urutan diameter lawan GT (lihat
# header: identitas lubang hanya pattern-match geometri).
# ---------------------------------------------------------------------------
def tol(gt):
    return 0.05 if gt < 5 else (0.1 if gt <= 10 else 0.2)


def snap90(deg):
    return int(round(deg / 90.0) * 90) % 360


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
# FIT TAMBAHAN — Kasa + RANSAC (6 Des 2026, perintah Eril: "kenapa ga
# pakai ransac juga di sr?"). DIPAKAI dari measure_eda.py (satu sumber,
# file yang sama di root repo) — TIDAK diduplikat di sini (koreksi
# 6 Des 2026: RANSAC sudah ada di measure_eda, jadi import saja).
# TIDAK ADA pembatasan pemilihan tepi: semua titik kontur dipakai;
# RANSAC memakai inlier band yang DI-SCALE dengan skala gambar
# (1,0 px di skala 1 = 4,0 px di skala 4) — ambang yang tidak di-scale
# terbukti terlalu ketat (verifikasi_fit_sr.py: L01 RANSAC skala 4
# 14,2962 dgn thr 1,0 px vs 14,2281 dgn thr 4,0 px).
# ---------------------------------------------------------------------------
from measure_eda import (fit_kasa, fit_ransac, contour_points,
                         largest_contour, fit_mic, compute_edge,
                         default_seg_params, EDGES, SUBPIXEL_EDGES)


# ---------------------------------------------------------------------------
# Metrik citra per lubang — disalin dari measure_eda.py (radial_profile,
# cross_radius, compute_image_metrics) + r50_spread (baru, 6 Des 2026).
# Dihitung PADA crop yang diukur (untuk model SR = gambar hasil SR),
# supaya CSV ini sama strukturnya dengan CSV sweep v2 dan efek model
# kelihatan per lubang: apakah SR mengubah plateau/kontras/esf tepi,
# dan apakah tepi jadi asimetris (r50_spread).
# Semua metrik px dilaporkan dalam px gambar ASLI (dibagi scale).
# ---------------------------------------------------------------------------
def _radial_profile(img, cx, cy, r_max):
    """Rata-rata gray pada lingkaran berjari-jari r, r = 0..r_max."""
    h, w = img.shape
    thetas = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    out = np.zeros(r_max + 1)
    for r in range(r_max + 1):
        xs = np.clip(np.round(cx + r * ct).astype(int), 0, w - 1)
        ys = np.clip(np.round(cy + r * st).astype(int), 0, h - 1)
        out[r] = img[ys, xs].mean()
    return out


def _cross_radius(rp, level):
    """Jari-jari (sub-pixel) saat profil radial pertama kali melewati
    `level`. NaN bila tidak pernah lewat."""
    if len(rp) < 2 or not np.isfinite(level):
        return float("nan")
    for i in range(len(rp) - 1):
        y0, y1 = rp[i], rp[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if (y0 - level) * (y1 - level) <= 0 and y0 != y1:
            return float(i + (level - y0) / (y1 - y0))
    return float("nan")


def _r50_in_direction(gray, cx, cy, angle, r_est):
    """r50 sepanjang satu arah (ray). Profil TURUN dengan r (lubang
    terang di tengah, plat gelap di luar)."""
    rs = np.arange(0.3 * r_est, 1.7 * r_est, 0.5)
    vals = []
    for r in rs:
        x = int(round(cx + r * math.cos(angle)))
        y = int(round(cy + r * math.sin(angle)))
        if 0 <= y < gray.shape[0] and 0 <= x < gray.shape[1]:
            vals.append(float(gray[y, x]))
        else:
            vals.append(float("nan"))
    vals = np.array(vals)
    if np.all(~np.isfinite(vals)):
        return float("nan")
    hi = np.nanmax(vals[: max(2, int(len(vals) * 0.3))])
    lo = np.nanmin(vals[int(len(vals) * 0.7):])
    if not np.isfinite(hi) or not np.isfinite(lo) or hi - lo < 5:
        return float("nan")
    try:
        return float(np.interp(lo + 0.5 * (hi - lo), vals[::-1], rs[::-1]))
    except Exception:
        return float("nan")


def hole_image_metrics(crop_gray, scale, gt_mm, mmpp):
    """Metrik citra satu lubang dari crop-nya (gray). Kembalikan dict
    dengan kunci-kunci CSV (px dalam px gambar ASLI). Kosong bila gagal
    (pemanggil mengisi '' di CSV)."""
    out = {}
    try:
        gray = crop_gray
        h, w = gray.shape
        mask = segment_hole_mask(gray, scale=float(scale))
        if mask is None:
            return out
        r_otsu = math.sqrt(float(cv2.countNonZero(mask)) / math.pi)
        if not np.isfinite(r_otsu) or r_otsu <= 0:
            return out
        mic = maximum_inscribed_circle(mask)
        if mic is None:
            ccx, ccy = w / 2.0, h / 2.0
        else:
            ccx, ccy, _r = mic
        # --- metrik radial (sama seperti measure_eda.compute_image_metrics)
        r_max = int(min(h, w) // 2) - 1
        if r_max <= 5:
            return out
        rp = _radial_profile(gray, ccx, ccy, r_max)
        inner = rp[:max(3, int(0.3 * r_otsu))]
        outer_idx = int(1.3 * r_otsu) + 1
        if outer_idx >= len(rp) - 2:
            return out
        outer = rp[outer_idx:]
        plateau = float(np.median(inner))
        dark = float(np.median(outer))
        mid = (plateau + dark) / 2.0
        r50 = _cross_radius(rp, mid)
        r10 = _cross_radius(rp, dark + 0.1 * (plateau - dark))
        r90 = _cross_radius(rp, dark + 0.9 * (plateau - dark))
        width = (abs(r10 - r90) if np.isfinite(r10) and np.isfinite(r90)
                 else float("nan"))
        r_gt_px = (gt_mm / 2.0) / mmpp
        shift_px = r50 - r_gt_px if np.isfinite(r50) else float("nan")
        s = float(scale)
        out["gray_crop"] = float(gray.mean())
        out["plateau"] = plateau
        out["dark_level"] = dark
        out["edge_contrast"] = float(abs(plateau - dark))
        out["esf_width_px"] = float(width / s) if np.isfinite(width) else ""
        out["r50_px"] = float(r50 / s) if np.isfinite(r50) else ""
        out["sat_frac"] = float((gray >= 250).mean())
        out["d_px_detect"] = float(2.0 * r_otsu / s)
        out["esf_shift_vs_gt_px"] = (float(shift_px / s)
                                     if np.isfinite(shift_px) else "")
        out["esf_shift_vs_gt_mm"] = (float(shift_px / s * mmpp)
                                     if np.isfinite(shift_px) else "")
        # --- r50_spread: asimetri tepi (8 arah). ---
        angles = [math.radians(a) for a in
                  (-90, -45, 0, 45, 90, 135, 180, -135)]
        r50s = [_r50_in_direction(gray, ccx, ccy, a, r_otsu)
                for a in angles]
        arr = np.array([v for v in r50s if np.isfinite(v)])
        if len(arr) >= 4:
            spread = float(arr.max() - arr.min())
            out["r50_spread_px"] = float(spread / s)
            out["r50_spread_mm"] = float(spread / s * mmpp)
        else:
            out["r50_spread_px"] = ""
            out["r50_spread_mm"] = ""
    except Exception:
        return {}
    return out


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
# Deteksi + crop (pola run_edsr_subset.py: identitas lubang HANYA
# pattern-match geometri, TANPA cross-check GT).
# ---------------------------------------------------------------------------
def detect_and_match(img):
    """Deteksi 11 lubang + pattern-match ke REF_CENTERS (di-scale ke lebar
    foto). Kembalikan (holes_terurut_L01..L11, orientasi_deg, info) atau
    raise RuntimeError."""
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


def extract_crops(gray, holes):
    """Potong 11 crop lubang (gray, sisi = 3.1 * d_px di sekitar pusat
    live). Kembalikan {hole_id: crop_gray}. Crop kosong dilewati."""
    crops = {}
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
        crops[lid] = crop
    return crops


# ---------------------------------------------------------------------------
# Lokasi kode SR
# ---------------------------------------------------------------------------
def _is_repo_root(path):
    return os.path.isfile(os.path.join(path, "core", "sr_engine",
                                       "runner.py"))


def _is_sr_engine_dir(path):
    return os.path.isfile(os.path.join(path, "runner.py"))


def locate_ui_engine(script_dir, sr_root_arg):
    """Cari repo root UI (berisi core/sr_engine/runner.py).
    Kembalikan (repo_root, sr_engine_dir) atau (None, None)."""
    cands = []
    if sr_root_arg:
        cands.append(sr_root_arg)
    cands.append(script_dir)
    cands.append(os.getcwd())
    for c in cands:
        if not c:
            continue
        if _is_repo_root(c):
            return c, os.path.join(c, "core", "sr_engine")
        if _is_sr_engine_dir(c):
            return os.path.dirname(c), c
    return None, None


def locate_clean_root(script_dir, clean_root_arg):
    """Cari root skripsi-clean (berisi src/models.py + config.py)."""
    cands = []
    if clean_root_arg:
        cands.append(clean_root_arg)
    cands.append(os.path.join(script_dir, "skripsi-clean"))
    cands.append(os.path.join(os.getcwd(), "skripsi-clean"))
    cands.append(os.path.expanduser("~/workspace/skripsi-clean"))
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "src", "models.py")):
            return c
    return None


def default_work_dir(repo_root, script_dir):
    """Folder kerja engine SR. Prioritas: cache app yang sudah ada
    (core/models/sr_engine_work di bawah repo root) bila berisi bobot
    atau repo resmi — supaya engine pakai ulang cache dan TIDAK
    mengunduh lagi. Kalau cache itu tidak ada, pakai
    <root-repo>/sr_work seperti sebelumnya."""
    base = repo_root or script_dir
    cand = os.path.join(base, "core", "models", "sr_engine_work")
    if os.path.isdir(cand):
        try:
            names = os.listdir(cand)
        except OSError:
            names = []
        has_weight = any(os.path.isfile(os.path.join(cand, f))
                         for f in UI_WEIGHT_FILES.values())
        has_repo = any(n.endswith("_repo") and
                       os.path.isdir(os.path.join(cand, n)) for n in names)
        if has_weight or has_repo:
            return cand
    return os.path.join(base, "sr_work")


# ---------------------------------------------------------------------------
# Jalankan satu model SR di thread daemon dengan timeout (supaya model
# yang macet tidak menggantung seluruh run).
# ---------------------------------------------------------------------------
def _run_with_timeout(fn, timeout, label):
    """Jalankan fn() di thread daemon, tunggu sampai timeout detik.
    Kembalikan (ok, hasil_atau_pesan_error)."""
    box = {}

    def _target():
        try:
            box["result"] = fn()
        except Exception as exc:  # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"

    th = __import__("threading").Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return False, (f"{label} timeout setelah {timeout} dtk "
                       f"(engine masih jalan di latar, dilewati)")
    if "error" in box:
        return False, f"{label} gagal: {box['error']}"
    return True, box.get("result")


def run_ui_model(model_key, crops_bgr, work_dir, sr_engine_dir, timeout):
    """SR satu model lewat UI runner.run_engine_batch (subprocess).
    model_key: edsr/hat/realesrgan. Kembalikan dict lid->BGR x4.
    Melempar RuntimeError bila import/engine gagal."""
    ui_name = {"edsr": "EDSR", "hat": "HAT",
               "realesrgan": "Real-ESRGAN"}[model_key]
    repo_root = os.path.dirname(os.path.dirname(sr_engine_dir))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from core.sr_engine import runner  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"import core.sr_engine.runner gagal: {exc}")
    os.makedirs(work_dir, exist_ok=True)

    def _call():
        return runner.run_engine_batch(ui_name, dict(crops_bgr), work_dir)

    ok, res = _run_with_timeout(_call, timeout, f"UI {ui_name}")
    if not ok:
        raise RuntimeError(res)
    out = res
    # Cek kunci yang BENAR-BENAR diminta (L01..L11 di mode satu foto,
    # atau pid__L01 di mode batch) — BUKAN asumsi LIDS polos. BUG 6 Des
    # 2026: cek LIDS polos selalu gagal di mode batch (kunci gabungan
    # pid__lid), semua 6.513 foto EDSR jadi skip padahal engine jalan.
    missing = [k for k in crops_bgr if k not in out]
    if missing:
        raise RuntimeError(f"UI {ui_name} tidak menghasilkan crop: {missing}")
    return out


def run_clean_model(model_key, crops_bgr, clean_root):
    """SR satu model lewat skripsi-clean src (in-process, torch).
    Kembalikan dict lid->BGR x4. Melempar RuntimeError bila gagal
    (termasuk bobot belum ada — pesan FileNotFoundError-nya jelas)."""
    name, tier = CLEAN_TIERS[model_key]
    if clean_root not in sys.path:
        sys.path.insert(0, clean_root)
    try:
        from src import models, sr  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"import skripsi-clean gagal: {exc}")
    try:
        net, dev = models.load_model(name, tier, SR_SCALE)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"muat bobot {name} {tier or ''} x{SR_SCALE} "
                           f"gagal: {exc}")
    out = {}
    errors = []
    for lid, bgr in crops_bgr.items():
        try:
            out[lid] = sr.upscale(bgr, name, SR_SCALE, tier=tier,
                                  net=net, dev=dev)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{lid}: {exc}")
    if not out:
        raise RuntimeError("skripsi-clean: semua crop gagal: "
                           + "; ".join(errors))
    if errors:
        print(f"  [peringatan] skripsi-clean {name}: crop gagal: "
              + "; ".join(errors), flush=True)
    return out


def clean_weights_exist(model_key, clean_root):
    """Cek bobot skripsi-clean ada (tanpa import torch)."""
    if not clean_root:
        return False
    try:
        sys.path.insert(0, clean_root) if clean_root not in sys.path else None
        import config as clean_config  # noqa: PLC0415
        name, tier = CLEAN_TIERS[model_key]
        rel = clean_config.WEIGHT_FILES.get((name, tier, SR_SCALE))
        if rel is None:
            return False
        return (clean_config.MODELS_DIR / rel).exists()
    except Exception:  # noqa: BLE001
        return False


def upscale_model(model_key, crops_gray, work_dir, sr_engine_dir,
                  clean_root, timeout, offline):
    """Upscale 11 crop dengan satu model SR. Urutan: UI engine dulu,
    lalu fallback skripsi-clean. Kembalikan (dict lid->gray x4, info)
    atau (None, alasan_skip)."""
    crops_bgr = {lid: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                 for lid, g in crops_gray.items()}
    # --offline: jangan sentuh network; UI hanya bila bobot sudah ada.
    if offline and sr_engine_dir:
        wf = os.path.join(work_dir, UI_WEIGHT_FILES[model_key])
        if not os.path.isfile(wf):
            ui_note = (f"bobot UI belum ada di {work_dir} "
                       f"({UI_WEIGHT_FILES[model_key]})")
        else:
            ui_note = None
    else:
        ui_note = None
    if sr_engine_dir and ui_note is None:
        try:
            out_bgr = run_ui_model(model_key, crops_bgr, work_dir,
                                   sr_engine_dir, timeout)
            out = {lid: cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
                   for lid, b in out_bgr.items()}
            return out, "UI"
        except Exception as exc:  # noqa: BLE001
            ui_note = f"UI gagal: {exc}"
    elif sr_engine_dir is None:
        ui_note = "kode UI core/sr_engine tidak ditemukan"
    # Fallback skripsi-clean.
    if clean_root:
        try:
            out_bgr = run_clean_model(model_key, crops_bgr, clean_root)
            out = {lid: cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
                   for lid, b in out_bgr.items()}
            return out, "skripsi-clean"
        except Exception as exc:  # noqa: BLE001
            clean_note = f"skripsi-clean gagal: {exc}"
    else:
        clean_note = "skripsi-clean tidak ditemukan"
    return None, (f"{ui_note}; {clean_note}" if ui_note else clean_note)


class SRSession:
    """Satu sesi model SR untuk BANYAK foto. Bobot dimuat SEKALI,
    bukan sekali per foto (itu yang membuat loop `for` per foto
    lambat: tiap panggilan memuat ulang bobot ~40 MB + start Python
    + torch).

    - skripsi-clean: model dimuat sekali (in-process), dipakai ulang
      untuk semua foto.
    - UI engine: subprocess dimuat per PANGGILAN engine; jadi crop
      dari beberapa foto digabung jadi SATU panggilan (batch_size
      foto per panggilan) supaya bobot tidak dimuat ulang per foto.

    Pakai: buat sekali, lalu panggil upscale_photos() dengan daftar
    (photo_id, {lid: gray}). Kembalikan {photo_id: (dict lid->gray
    x4 atau None, info)}.
    """
    def __init__(self, model_key, work_dir, sr_engine_dir, clean_root,
                 timeout, offline, batch_size=10, prefer_clean=False):
        self.model_key = model_key
        self.batch_size = max(1, int(batch_size))
        self.timeout = timeout
        self.offline = offline
        self.work_dir = work_dir
        self.sr_engine_dir = sr_engine_dir
        self.clean_root = clean_root
        self.net = None
        self.dev = None
        self.via = None
        self.load_error = ""
        # BARU (7 Des 2026): waktu inference SR per foto (detik), diisi
        # upscale_photos() — {photo_id: seconds}. Jalur UI (batch):
        # waktu batch dibagi jumlah foto dalam batch (rata-rata per foto).
        self.upscale_s = {}

        def _load_clean():
            name, tier = CLEAN_TIERS[model_key]
            if clean_root not in sys.path:
                sys.path.insert(0, clean_root)
            from src import models  # noqa: PLC0415
            self.net, self.dev = models.load_model(name, tier, SR_SCALE)
            self.via = "skripsi-clean"

        def _use_ui():
            if offline:
                wf = os.path.join(work_dir, UI_WEIGHT_FILES[model_key])
                if not os.path.isfile(wf):
                    self.load_error = (f"bobot UI belum ada di {work_dir}")
                    return False
            self.via = "UI"
            return True

        # Urutan jalur: default UI dulu (sama seperti mode satu foto);
        # --prefer-clean membalik: skripsi-clean dulu (model dimuat
        # sekali in-process — paling efisien untuk batch besar).
        if prefer_clean:
            if clean_root and clean_weights_exist(model_key, clean_root):
                try:
                    _load_clean()
                except Exception as exc:  # noqa: BLE001
                    self.load_error = f"skripsi-clean gagal: {exc}"
            if self.via is None and sr_engine_dir:
                _use_ui()
        else:
            if sr_engine_dir:
                _use_ui()
            if self.via is None and clean_root:
                try:
                    _load_clean()
                except Exception as exc:  # noqa: BLE001
                    self.load_error = (f"skripsi-clean gagal: {exc}")
        if self.via is None and not self.load_error:
            self.load_error = "tidak ada jalur SR (UI + skripsi-clean)"

    def upscale_photos(self, photo_crops):
        """Upscale crop dari banyak foto sekaligus.

        photo_crops: list [(photo_id, {lid: gray}), ...].
        Kembalikan {photo_id: (dict lid->gray x4 atau None, info)}.
        """
        out = {}
        if self.via is None:
            for pid, _c in photo_crops:
                out[pid] = (None, self.load_error or "tidak ada jalur SR")
            return out
        if self.via == "skripsi-clean":
            from src import sr  # noqa: PLC0415
            name, tier = CLEAN_TIERS[self.model_key]
            for pid, crops_gray in photo_crops:
                t_up = time.time()
                crops_bgr = {lid: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                             for lid, g in crops_gray.items()}
                res = {}
                errors = []
                for lid, bgr in crops_bgr.items():
                    try:
                        res[lid] = sr.upscale(bgr, name, SR_SCALE,
                                              tier=tier, net=self.net,
                                              dev=self.dev)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{lid}: {exc}")
                if not res:
                    out[pid] = (None, "skripsi-clean: semua crop gagal: "
                                + "; ".join(errors))
                    self.upscale_s[pid] = round(time.time() - t_up, 3)
                    continue
                gray_out = {lid: cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
                            for lid, b in res.items()}
                out[pid] = (gray_out, "skripsi-clean")
                self.upscale_s[pid] = round(time.time() - t_up, 3)
            return out
        # UI engine: gabung crop beberapa foto per panggilan.
        for i in range(0, len(photo_crops), self.batch_size):
            chunk = photo_crops[i:i + self.batch_size]
            t_batch = time.time()
            combined = {}
            for pid, crops_gray in chunk:
                for lid, g in crops_gray.items():
                    combined[f"{pid}__{lid}"] = cv2.cvtColor(
                        g, cv2.COLOR_GRAY2BGR)
            try:
                out_bgr = run_ui_model(self.model_key, combined,
                                       self.work_dir, self.sr_engine_dir,
                                       self.timeout)
            except Exception as exc:  # noqa: BLE001
                for pid, _c in chunk:
                    out[pid] = (None, f"UI gagal: {exc}")
                    self.upscale_s[pid] = round(time.time() - t_batch, 3)
                continue
            dt_batch = time.time() - t_batch
            for pid, _c in chunk:
                self.upscale_s[pid] = round(dt_batch / max(len(chunk), 1), 3)
            for pid, _c in chunk:
                gray_out = {}
                for lid in LIDS:
                    key = f"{pid}__{lid}"
                    if key in out_bgr:
                        gray_out[lid] = cv2.cvtColor(
                            out_bgr[key], cv2.COLOR_BGR2GRAY)
                if not gray_out:
                    out[pid] = (None, "UI: tidak ada crop kembali")
                else:
                    out[pid] = (gray_out, "UI")
        return out


# ---------------------------------------------------------------------------
# Ukur + ringkas
# ---------------------------------------------------------------------------
def measure_crops(crops_gray, scale, mmpp, edge="otsu", seg_params=None):
    """MIC + Kasa + RANSAC tiap crop + metrik citra per lubang.
    Kembalikan (measured, metrics, fits):
    measured = {lid: (d_mm_atau_None, status)} — MIC (utama, seperti dulu);
    fits = {lid: {"kasa": d_mm_atau_None, "ransac": d_mm_atau_None}}.
    Tepi dipakai dari measure_eda.compute_edge (satu sumber — JANGAN
    duplikat logika segmentasi di sini): edge apa pun di EDGES
    (otsu/canny/zernike-approx/adaptive/clahe-otsu/canny-steger/
    canny-zernike) + parameter segmentasi seg_params. Mask dihitung
    SEKALI per crop untuk tepi itu, lalu dipakai bertiga: MIC dari
    mask, Kasa/RANSAC dari titik tepi yang sama — tidak ada
    pembatasan pemilihan tepi (semua titik dipakai). Ambang inlier
    RANSAC di-scale: 1,0 px x scale (4,0 px di skala 4) supaya
    pemilihan tepi tidak jadi lebih ketat dari skala 1. mmpp_eff =
    mmpp / scale. Untuk tepi sub-pixel, r_otsu diambil dari mask
    Otsu crop itu (pusat lubang = centroid mask Otsu)."""
    mmpp_eff = mmpp / float(scale)
    p = default_seg_params() if seg_params is None else seg_params
    res = {}
    metrics = {}
    fits = {}
    for lid in LIDS:
        crop = crops_gray.get(lid)
        if crop is None:
            res[lid] = (None, "crop-hilang")
            metrics[lid] = {}
            fits[lid] = {"kasa": None, "ransac": None}
            continue
        try:
            gray = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    if crop.ndim == 3 else crop)
            h, w = gray.shape[:2]
            # Mask Otsu dulu: jari-jari acuan + pusat lubang untuk
            # tepi sub-pixel (dan untuk edge == "otsu" langsung dipakai).
            mask_o, cont_o, _lbl = compute_edge(
                "otsu", gray, w / 2.0, h / 2.0, None,
                scale=float(scale), params=p)
            if mask_o is None:
                res[lid] = (None,
                            "mic-gagal: Hole silhouette not found in ROI.")
                metrics[lid] = {}
                fits[lid] = {"kasa": None, "ransac": None}
                continue
            r_otsu = math.sqrt(float(cv2.countNonZero(mask_o)) / math.pi)
            mm = cv2.moments(mask_o)
            if mm["m00"] > 0:
                ccx, ccy = mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]
            else:
                ccx, ccy = w / 2.0, h / 2.0
            if edge == "otsu":
                mask, cont = mask_o, cont_o
                pts = contour_points(cont) if cont is not None else None
            else:
                d_px_detect = float(min(h, w)) / CROP_FACTOR
                mask, cont, _lbl = compute_edge(
                    edge, gray, ccx, ccy, r_otsu, scale=float(scale),
                    params=p, d_px_detect=d_px_detect)
                if mask is None and cont is None:
                    res[lid] = (None, f"edge-{edge}-gagal")
                    metrics[lid] = {}
                    fits[lid] = {"kasa": None, "ransac": None}
                    continue
                pts = (cont if edge in SUBPIXEL_EDGES
                       else contour_points(cont))
        except Exception as exc:  # noqa: BLE001
            res[lid] = (None, f"segmentasi-error: {exc}")
            metrics[lid] = {}
            fits[lid] = {"kasa": None, "ransac": None}
            continue
        # MIC dari mask (fit_mic -> diameter px).
        d_mic = None
        mic_err = None
        try:
            d_mic = fit_mic(mask)
        except Exception as exc:  # noqa: BLE001
            mic_err = f"mic-error: {exc}"
        if d_mic is not None and math.isfinite(d_mic) and d_mic > 0:
            res[lid] = (float(d_mic) * mmpp_eff, "ok")
        else:
            res[lid] = (None, mic_err or
                        "mic-gagal: MIC computation failed.")
        # Kasa + RANSAC dari titik tepi yang sama.
        d_kasa = d_ransac = None
        try:
            if pts is not None and len(pts) >= 3:
                d = fit_kasa(pts)
                if d is not None and math.isfinite(d) and d > 0:
                    d_kasa = float(d) * mmpp_eff
                d = fit_ransac(pts, thresh_px=1.0 * float(scale))
                if d is not None and math.isfinite(d) and d > 0:
                    d_ransac = float(d) * mmpp_eff
        except Exception:
            pass
        fits[lid] = {"kasa": d_kasa, "ransac": d_ransac}
        # Metrik citra (tidak fatal bila gagal — CSV diisi '').
        try:
            metrics[lid] = hole_image_metrics(gray, float(scale),
                                              GT_VMS[lid], mmpp)
        except Exception:
            metrics[lid] = {}
    return res, metrics, fits


def summarize_fits(fits):
    """Statistik per fit (kasa/ransac) dari {lid: {fit: d_mm}}.
    Kembalikan {fit: {bias, mae, lolos, n_ukur}}."""
    out = {}
    for fit in ("kasa", "ransac"):
        errs, lolos = [], 0
        for lid in LIDS:
            d_mm = (fits or {}).get(lid, {}).get(fit)
            gt = GT_VMS[lid]
            if d_mm is None or not math.isfinite(d_mm):
                continue
            err = d_mm - gt
            errs.append(err)
            if abs(err) <= tol(gt):
                lolos += 1
        if not errs:
            out[fit] = {"bias": None, "mae": None, "lolos": 0, "n_ukur": 0}
        else:
            arr = np.array(errs, dtype=float)
            out[fit] = {"bias": float(arr.mean()),
                        "mae": float(np.abs(arr).mean()),
                        "lolos": int(lolos), "n_ukur": int(len(arr))}
    return out


def summarize(measured):
    """Statistik per model dari {lid: (d_mm_atau_None, status)}.
    Kembalikan dict bias/mae/sd/maxae/lolos + list error (hanya lubang
    yang terukur; lubang gagal dihitung TIDAK lolos)."""
    errs, lolos = [], 0
    for lid in LIDS:
        d_mm, _st = measured.get(lid, (None, "?"))
        gt = GT_VMS[lid]
        if d_mm is None or not math.isfinite(d_mm):
            continue
        err = d_mm - gt
        errs.append(err)
        if abs(err) <= tol(gt):
            lolos += 1
    if not errs:
        return {"bias": None, "mae": None, "sd": None, "maxae": None,
                "lolos": 0, "n_ukur": 0}
    arr = np.array(errs, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"bias": float(arr.mean()), "mae": float(np.abs(arr).mean()),
            "sd": sd, "maxae": float(np.abs(arr).max()),
            "lolos": int(lolos), "n_ukur": int(len(arr))}


def _fmt(x, nd=4):
    return "" if x is None else f"{x:.{nd}f}"


def print_model_table(photo_file, model, measured, summ, lolos_raw,
                      summ_fits=None):
    """Tabel per lubang + ringkasan satu model ke console."""
    print(f"\n=== {model.upper()} (x{SR_SCALE if model != 'raw' else 1}) "
          f"— {photo_file} ===")
    print(f"{'lubang':>6} {'terukur_mm':>10} {'GT_mm':>7} "
          f"{'selisih_mm':>10}  lolos")
    for lid in LIDS:
        d_mm, st = measured.get(lid, (None, "?"))
        gt = GT_VMS[lid]
        if d_mm is None:
            print(f"{lid:>6} {'--':>10} {gt:7.3f} {'--':>10}  "
                  f"tidak ({st})")
        else:
            err = d_mm - gt
            ok = abs(err) <= tol(gt)
            print(f"{lid:>6} {d_mm:10.4f} {gt:7.3f} {err:+10.4f}  "
                  f"{'YA' if ok else 'tidak'}")
    if summ["bias"] is None:
        print("RINGKASAN: tidak ada lubang terukur")
        return
    delta = summ["lolos"] - lolos_raw if lolos_raw is not None else None
    kata = ""
    if delta is not None:
        kata = (" — NAIK +%d dari RAW" % delta if delta > 0 else
                " — TURUN %d dari RAW" % delta if delta < 0 else
                " — SAMA dengan RAW")
    print(f"RINGKASAN {model.upper()}: bias {summ['bias']:+.4f} mm | "
          f"MAE {summ['mae']:.4f} | SD {summ['sd']:.4f} | "
          f"MaxAE {summ['maxae']:.4f} | lolos {summ['lolos']}/11{kata}")
    if summ_fits:
        for fit in ("kasa", "ransac"):
            sf = summ_fits.get(fit, {})
            if sf.get("bias") is not None:
                print(f"  {fit.upper()}: bias {sf['bias']:+.4f} mm | "
                      f"MAE {sf['mae']:.4f} | lolos {sf['lolos']}/11")


# ---------------------------------------------------------------------------
# CSV (append)
# ---------------------------------------------------------------------------
METRIC_KEYS = ["gray_crop", "plateau", "dark_level", "edge_contrast",
               "esf_width_px", "r50_px", "sat_frac", "d_px_detect",
               "esf_shift_vs_gt_px", "esf_shift_vs_gt_mm",
               "r50_spread_px", "r50_spread_mm"]


def _metric_row(metrics, lid):
    """Dict kolom metrik untuk satu lubang ('' bila tidak ada)."""
    m = (metrics or {}).get(lid, {}) or {}
    row = {}
    for k in METRIC_KEYS:
        v = m.get(k, "")
        if v == "" or v is None:
            row[k] = ""
        elif isinstance(v, float) and not math.isfinite(v):
            row[k] = ""
        elif isinstance(v, float):
            row[k] = f"{v:.4f}"
        else:
            row[k] = v
    return row


def append_csv(csv_path, photo_file, model, scale, measured, summ,
               lolos_raw, seconds, status="ok", catatan="", res=None,
               metrics=None, fits=None, summ_fits=None, edge="otsu",
               seg_params=None, upscale_s=None, n_holes=11):
    """Tulis 11 baris detail + 1 baris ringkasan (append; header hanya
    bila file baru/kosong). Resource (CPU/GPU/RAM) dicatat di baris
    RINGKASAN saja; baris per lubang dikosongkan. Metrik citra per
    lubang dicatat di baris per lubang. fits = {lid: {kasa, ransac}}
    (d_mm) dan summ_fits = {fit: {bias, mae, lolos}} ditulis ke kolom
    d_mm_kasa/err_mm_kasa/d_mm_ransac/err_mm_ransac (per lubang) dan
    bias_kasa/mae_kasa/lolos_kasa/bias_ransac/mae_ransac/lolos_ransac
    (baris RINGKASAN). edge/seg_params dicatat di kolom edge_* tiap
    baris supaya config tidak tertukar."""
    need_header = (not os.path.isfile(csv_path)
                   or os.path.getsize(csv_path) == 0)
    delta = (summ["lolos"] - lolos_raw
             if (summ["lolos"] is not None and lolos_raw is not None)
             else "")
    res = res or {}
    fits = fits or {}
    summ_fits = summ_fits or {}
    seg = _seg_row(edge, seg_params)
    # Waktu inference SR per foto / per lubang (BARU 7 Des 2026).
    up_s = (f"{upscale_s:.3f}" if upscale_s is not None else "")
    up_ph = (f"{upscale_s / max(n_holes, 1):.4f}"
             if upscale_s is not None else "")
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if need_header:
            w.writeheader()
        for lid in LIDS:
            d_mm, st = measured.get(lid, (None, "?"))
            gt = GT_VMS[lid]
            mrow = _metric_row(metrics, lid)
            frow = _fit_row(fits, lid, gt)
            if d_mm is None:
                w.writerow({"photo_file": photo_file, "model": model,
                            "scale": scale, "hole_id": lid, "d_mm": "",
                            "gt_mm": f"{gt:.3f}", "err_mm": "",
                            "pass": 0, "bias": "", "mae": "", "sd": "",
                            "maxae": "", "lolos": "", "lolos_raw": "",
                            "delta_lolos": "", "status": st,
                            "seconds": seconds, "upscale_s": up_s,
                            "upscale_s_per_hole": up_ph,
                            "catatan": catatan,
                            "gpu_name": "", "gpu_mem_used_MB": "",
                            "gpu_mem_total_MB": "", "gpu_util_pct": "",
                            "cpu_pct": "", "ram_used_MB": "",
                            "ram_total_MB": "", "proc_rss_MB": "",
                            **mrow, **frow, **seg})
            else:
                err = d_mm - gt
                w.writerow({"photo_file": photo_file, "model": model,
                            "scale": scale, "hole_id": lid,
                            "d_mm": f"{d_mm:.4f}", "gt_mm": f"{gt:.3f}",
                            "err_mm": f"{err:+.4f}",
                            "pass": 1 if abs(err) <= tol(gt) else 0,
                            "bias": "", "mae": "", "sd": "", "maxae": "",
                            "lolos": "", "lolos_raw": "", "delta_lolos": "",
                            "status": "ok", "seconds": seconds,
                            "upscale_s": up_s,
                            "upscale_s_per_hole": up_ph,
                            "catatan": catatan,
                            "gpu_name": "", "gpu_mem_used_MB": "",
                            "gpu_mem_total_MB": "", "gpu_util_pct": "",
                            "cpu_pct": "", "ram_used_MB": "",
                            "ram_total_MB": "", "proc_rss_MB": "",
                            **mrow, **frow, **seg})
        sf = {f: summ_fits.get(f, {}) for f in ("kasa", "ransac")}
        w.writerow({"photo_file": photo_file, "model": model, "scale": scale,
                    "hole_id": "RINGKASAN", "d_mm": "", "gt_mm": "",
                    "err_mm": "", "pass": "",
                    "bias": _fmt(summ["bias"]), "mae": _fmt(summ["mae"]),
                    "sd": _fmt(summ["sd"]), "maxae": _fmt(summ["maxae"]),
                    "lolos": summ["lolos"],
                    "lolos_raw": lolos_raw if lolos_raw is not None else "",
                    "delta_lolos": delta, "status": status,
                    "seconds": seconds, "upscale_s": up_s,
                    "upscale_s_per_hole": up_ph, "catatan": catatan,
                    "gpu_name": _res_str(res, "gpu_name"),
                    "gpu_mem_used_MB": _res_str(res, "gpu_mem_used_MB"),
                    "gpu_mem_total_MB": _res_str(res, "gpu_mem_total_MB"),
                    "gpu_util_pct": _res_str(res, "gpu_util_pct"),
                    "cpu_pct": _res_str(res, "cpu_pct"),
                    "ram_used_MB": _res_str(res, "ram_used_MB"),
                    "ram_total_MB": _res_str(res, "ram_total_MB"),
                    "proc_rss_MB": _res_str(res, "proc_rss_MB"),
                    "bias_kasa": _fmt(sf["kasa"].get("bias")),
                    "mae_kasa": _fmt(sf["kasa"].get("mae")),
                    "lolos_kasa": sf["kasa"].get("lolos", ""),
                    "bias_ransac": _fmt(sf["ransac"].get("bias")),
                    "mae_ransac": _fmt(sf["ransac"].get("mae")),
                    "lolos_ransac": sf["ransac"].get("lolos", ""),
                    **seg})


def _fit_row(fits, lid, gt):
    """Satu baris kolom fit (kasa/ransac) untuk satu lubang."""
    out = {"d_mm_kasa": "", "err_mm_kasa": "",
           "d_mm_ransac": "", "err_mm_ransac": ""}
    for fit in ("kasa", "ransac"):
        d = (fits or {}).get(lid, {}).get(fit)
        if d is not None and math.isfinite(d):
            out[f"d_mm_{fit}"] = f"{d:.4f}"
            out[f"err_mm_{fit}"] = f"{d - gt:+.4f}"
    return out


def append_skip_row(csv_path, photo_file, model, reason, seconds=0.0,
                    res=None, edge="otsu", seg_params=None):
    """Satu baris ringkasan untuk model yang di-skip."""
    need_header = (not os.path.isfile(csv_path)
                   or os.path.getsize(csv_path) == 0)
    res = res or {}
    seg = _seg_row(edge, seg_params)
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if need_header:
            w.writeheader()
        w.writerow({"photo_file": photo_file, "model": model,
                    "scale": SR_SCALE, "hole_id": "RINGKASAN", "d_mm": "",
                    "gt_mm": "", "err_mm": "", "pass": "", "bias": "",
                    "mae": "", "sd": "", "maxae": "", "lolos": "",
                    "lolos_raw": "", "delta_lolos": "", "status": "skip",
                    "seconds": seconds, "catatan": reason,
                    "gpu_name": _res_str(res, "gpu_name"),
                    "gpu_mem_used_MB": _res_str(res, "gpu_mem_used_MB"),
                    "gpu_mem_total_MB": _res_str(res, "gpu_mem_total_MB"),
                    "gpu_util_pct": _res_str(res, "gpu_util_pct"),
                    "cpu_pct": _res_str(res, "cpu_pct"),
                    "ram_used_MB": _res_str(res, "ram_used_MB"),
                    "ram_total_MB": _res_str(res, "ram_total_MB"),
                    "proc_rss_MB": _res_str(res, "proc_rss_MB"),
                    **seg})


# ---------------------------------------------------------------------------
# MODE BATCH — banyak foto, bobot dimuat SEKALI
# ---------------------------------------------------------------------------
def _save_sr_crops(save_dir, photo_file, model, up_gray, fmt="jpg"):
    """Simpan crop hasil SR (x4, gray) buat inspeksi visual / ukur
    ulang tanpa upscale lagi. Nama: <foto>__<lubang>_<model>.<fmt>.
    fmt jpg (default, kualitas 92 — buat inspeksi visual) atau png
    (lossless — buat ukur ulang dari crop tersimpan, mis. mode
    --saved-sr-dir). Dipakai --save-sr-dir."""
    if not save_dir or not up_gray:
        return
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.splitext(photo_file)[0]
    fmt = (fmt or "jpg").lower()
    for lid, g in up_gray.items():
        p = os.path.join(save_dir, f"{base}__{lid}_{model}.{fmt}")
        if fmt == "png":
            cv2.imwrite(p, g)
        else:
            cv2.imwrite(p, g, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _collect_batch_photos(args):
    """Daftar path foto untuk mode batch. Kembalikan list path (urut)."""
    photos = []
    if args.list:
        base = args.photo_dir or os.path.dirname(
            os.path.abspath(args.list)) or os.getcwd()
        with open(args.list, encoding="utf-8") as fh:
            for line in fh:
                name = line.strip()
                if not name or name.startswith("#"):
                    continue
                p = name if os.path.isabs(name) else os.path.join(base, name)
                photos.append(p)
    if args.input_dir:
        exts = (".png", ".jpg", ".jpeg")
        for name in sorted(os.listdir(args.input_dir)):
            if name.lower().endswith(exts):
                photos.append(os.path.join(args.input_dir, name))
    return photos


def _done_in_csv(out_csv):
    """(photo_file, model) yang sudah selesai + lolos RAW per foto.
    Dipakai --resume. Kembalikan (done_set, lolos_raw_dict)."""
    done = set()
    lolos_raw = {}
    if not out_csv or not os.path.isfile(out_csv):
        return done, lolos_raw
    try:
        with open(out_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("hole_id") != "RINGKASAN":
                    continue
                pf = row.get("photo_file", "")
                m = row.get("model", "")
                if not pf or not m:
                    continue
                # Baris skip (mis. UI SR gagal) BUKAN selesai — resume
                # harus mengulang model itu, bukan melewatinya. BUG 6 Des
                # 2026: 6.513 baris skip EDSR ikut dihitung selesai,
                # resume jadi melewati semua foto itu selamanya.
                if row.get("status") == "skip":
                    continue
                done.add((pf, m))
                if m == "raw":
                    try:
                        lolos_raw[pf] = int(row.get("lolos") or 0)
                    except ValueError:
                        pass
    except Exception:
        return set(), {}
    return done, lolos_raw


def _free_gpu():
    """Kosongkan cache CUDA (bila torch ada) supaya VRAM tidak
    menumpuk antar chunk. Dipanggil tiap selesai satu chunk."""
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run_batch(args, _alarm):
    """Mode batch: proses banyak foto dalam SATU proses; bobot SR
    dimuat sekali (SRSession), bukan sekali per foto.

    Streaming per chunk (default 50 foto): tiap chunk dideteksi,
    diukur RAW/Bicubic, di-SR, ditulis ke CSV, lalu DIBUANG dari RAM
    (del + gc.collect + torch.cuda.empty_cache). Tanpa chunking,
    semua crop (7.701 foto x 11 crop ~12 GB) + semua hasil SR x4
    (~190 GB) ditahan di RAM sampai akhir — OOM di laptop 16 GB
    (kena 6 Des 2026, EDSR 7.701 foto, RTX 3070 Ti)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model = "realesrgan" if args.model == "real-esrgan" else args.model
    wanted = MODELS_ALL if model == "all" else [model]
    # Batch selalu menyertakan RAW sebagai pembanding (cepat, ~1 dtk/
    # foto) — tanpa RAW, kolom delta_lolos SR kosong dan tidak bisa
    # dibandingkan dengan baseline di CSV yang sama.
    if "raw" not in wanted:
        wanted = ["raw"] + wanted
    # Metode tepi + parameter segmentasi untuk run ini (diteruskan ke
    # semua measure_crops; default = Otsu baseline warisan).
    edge = getattr(args, "edge", "otsu") or "otsu"
    seg_params = _seg_params_from_args(args)
    print(f"tepi: {edge} | blur {seg_params['blur_type']} "
          f"{seg_params['blur_k']} | close {seg_params['close_k']} | "
          f"adaptive block {seg_params['adaptive_block']} "
          f"C {seg_params['adaptive_c']} | clahe clip "
          f"{seg_params['clahe_clip']}")
    photos = _collect_batch_photos(args)
    if not photos:
        print("Tidak ada foto: periksa --input-dir / --list / --photo-dir.")
        return 2
    n_total = len(photos)
    if args.sample is not None:
        import random
        rng = random.Random(args.seed)
        if args.sample < n_total:
            photos = rng.sample(photos, args.sample)
            print(f"--sample: {args.sample} foto acak dari {n_total} "
                  f"(seed {args.seed}).")
        else:
            print(f"--sample {args.sample} >= jumlah foto ({n_total}): "
                  "semua foto dipakai.")
    out_csv = args.output
    if not out_csv:
        tag = os.path.splitext(os.path.basename(
            args.list or args.input_dir or "batch"))[0]
        out_csv = os.path.join(os.getcwd(), f"hasil_{model}_{tag}.csv")
    done, lolos_raw_csv = _done_in_csv(out_csv) if args.resume else (set(), {})
    if args.resume and done:
        print(f"--resume: {len(done)} baris foto-model sudah ada di CSV, "
              "dilewati.")
    print(f"BATCH: {len(photos)} foto, model={wanted}, output={out_csv}")
    print("Cek GPU/CPU/RAM di awal (Eril: 'check gpu juga').")
    print_resource_check()
    repo_root, sr_engine_dir = locate_ui_engine(script_dir, args.sr_root)
    clean_root = locate_clean_root(script_dir, args.clean_root)
    work_dir = args.sr_work_dir or default_work_dir(repo_root, script_dir)
    print(f"UI engine: {sr_engine_dir or 'TIDAK DITEMUKAN'}")
    print(f"skripsi-clean: {clean_root or 'TIDAK DITEMUKAN'}")
    print(f"folder kerja SR: {work_dir}")

    # Sesi SR per model (bobot dimuat sekali di sini, dipakai ulang).
    sessions = {}
    for m in wanted:
        if m in ("raw", "bicubic"):
            continue
        sessions[m] = SRSession(
            m, work_dir, sr_engine_dir, clean_root, args.timeout,
            args.offline, batch_size=args.batch_size,
            prefer_clean=args.prefer_clean)
        s = sessions[m]
        print(f"model {m}: jalur {s.via or 'TIDAK ADA'}"
              + (f" (batch {s.batch_size} foto/panggilan)"
                 if s.via == "UI" else "")
              + (f" — {s.load_error}" if s.via is None else ""))

    t0 = time.time()
    n_ok = n_fail = n_skip = 0
    lolos_raw = dict(lolos_raw_csv)
    chunk_size = max(1, int(getattr(args, "chunk_size", 50)))
    n_chunks = (len(photos) + chunk_size - 1) // chunk_size
    print(f"Streaming per chunk: {chunk_size} foto/chunk, {n_chunks} chunk "
          f"(RAM dibebaskan tiap chunk — anti OOM).")
    any_staged = False
    for ci in range(n_chunks):
        chunk_paths = photos[ci * chunk_size:(ci + 1) * chunk_size]
        base = ci * chunk_size
        # Tahap 1: deteksi + crop foto chunk ini saja (cepat, tanpa
        # model). Foto yang semua modelnya sudah ada di CSV dilewati.
        staged = []  # (photo_path, photo_file, mmpp, crops, need)
        for j, photo_path in enumerate(chunk_paths, 1):
            i = base + j
            photo_file = os.path.basename(photo_path)
            need = [m for m in wanted if (photo_file, m) not in done]
            if not need:
                n_skip += 1
                continue
            img = cv2.imread(photo_path)
            if img is None:
                print(f"[{i}/{len(photos)}] {photo_file}: GAGAL baca — dilewati")
                n_fail += 1
                continue
            h, w = img.shape[:2]
            if args.mm_px is not None:
                mmpp = args.mm_px / (w / 3840.0)
            else:
                mmpp = MMPP_W_PLAT_4K / (w / 3840.0)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            try:
                holes, orient, det_info = detect_and_match(img)
            except Exception as exc:  # noqa: BLE001
                print(f"[{i}/{len(photos)}] {photo_file}: deteksi gagal "
                      f"({exc}) — dilewati")
                n_fail += 1
                continue
            crops = extract_crops(gray, holes)
            if len(crops) != 11:
                print(f"[{i}/{len(photos)}] {photo_file}: crop tidak lengkap "
                      f"({len(crops)}/11) — dilewati")
                n_fail += 1
                continue
            staged.append((photo_path, photo_file, mmpp, crops, need))
        if not staged:
            continue
        any_staged = True
        # Tahap 2: ukur RAW + Bicubic (cepat), dan siapkan crop SR.
        sr_crops = {m: [] for m in sessions}  # model -> [(photo_file, crops)]
        for photo_path, photo_file, mmpp, crops, need in staged:
            t_p = time.time()
            if "raw" in need:
                measured, metrics, fits = measure_crops(
                    crops, 1.0, mmpp, edge=edge, seg_params=seg_params)
                summ = summarize(measured)
                summ_fits = summarize_fits(fits)
                lolos_raw[photo_file] = summ["lolos"]
                res_raw = resource_snapshot()
                append_csv(out_csv, photo_file, "raw", 1, measured, summ,
                           None, round(time.time() - t_p, 1), res=res_raw,
                           metrics=metrics, fits=fits, summ_fits=summ_fits,
                           edge=edge, seg_params=seg_params)
            if "bicubic" in need:
                up = {lid: cv2.resize(g, None, fx=SR_SCALE, fy=SR_SCALE,
                                      interpolation=cv2.INTER_CUBIC)
                      for lid, g in crops.items()}
                measured_b, metrics_b, fits_b = measure_crops(
                    up, float(SR_SCALE), mmpp, edge=edge,
                    seg_params=seg_params)
                summ_b = summarize(measured_b)
                summ_fits_b = summarize_fits(fits_b)
                append_csv(out_csv, photo_file, "bicubic", SR_SCALE,
                           measured_b, summ_b, lolos_raw.get(photo_file),
                           round(time.time() - t_p, 1),
                           res=resource_snapshot(), metrics=metrics_b,
                           fits=fits_b, summ_fits=summ_fits_b, edge=edge,
                           seg_params=seg_params)
                _save_sr_crops(getattr(args, "save_sr_dir", None),
                               photo_file, "bicubic", up,
                               getattr(args, "save_sr_format", "jpg"))
                del up
            for m in sessions:
                if m in need:
                    sr_crops[m].append((photo_file, crops))
        # Tahap 3: SR per model untuk chunk ini (bobot sudah dimuat
        # sekali di SRSession).
        for m, sess in sessions.items():
            if not sr_crops[m]:
                continue
            if sess.via is None:
                print(f"[{m}] dilewati: {sess.load_error}")
                for photo_file, _c in sr_crops[m]:
                    append_skip_row(out_csv, photo_file, m, sess.load_error,
                                    0.0, res=resource_snapshot(), edge=edge,
                                    seg_params=seg_params)
                    n_skip += 1
                continue
            print(f"[{m}] upscale {len(sr_crops[m])} foto via {sess.via} ...")
            up_map = sess.upscale_photos(sr_crops[m])
            mmpp_by_file = {pf: mm for _p, pf, mm, _c, _n in staged}
            for photo_file, crops in sr_crops[m]:
                t_p = time.time()
                mmpp = mmpp_by_file[photo_file]
                up_gray, info = up_map.get(photo_file, (None, "?"))
                if up_gray is None:
                    print(f"  {photo_file}: {m} gagal ({info})")
                    append_skip_row(out_csv, photo_file, m, info,
                                    round(time.time() - t_p, 1),
                                    res=resource_snapshot(), edge=edge,
                                    seg_params=seg_params)
                    n_fail += 1
                    continue
                measured, metrics, fits = measure_crops(
                    up_gray, float(SR_SCALE), mmpp, edge=edge,
                    seg_params=seg_params)
                summ = summarize(measured)
                summ_fits = summarize_fits(fits)
                append_csv(out_csv, photo_file, m, SR_SCALE, measured, summ,
                           lolos_raw.get(photo_file),
                           round(time.time() - t_p, 1),
                           res=resource_snapshot(), metrics=metrics,
                           fits=fits, summ_fits=summ_fits, edge=edge,
                           seg_params=seg_params,
                           upscale_s=sess.upscale_s.get(photo_file),
                           n_holes=len(crops))
                # Simpan crop SR buat inspeksi visual (--save-sr-dir).
                _save_sr_crops(getattr(args, "save_sr_dir", None),
                               photo_file, m, up_gray,
                               getattr(args, "save_sr_format", "jpg"))
                n_ok += 1
            del up_map
        # Bebaskan RAM chunk ini sebelum chunk berikut (anti OOM).
        del staged, sr_crops
        gc.collect()
        _free_gpu()
        print(f"[chunk {ci + 1}/{n_chunks}] selesai — total OK {n_ok}, "
              f"gagal {n_fail}, skip {n_skip}")
    if not any_staged:
        print("Tidak ada foto yang perlu diproses "
              "(semua sudah ada di CSV atau gagal deteksi).")
        return 0
    dt = time.time() - t0
    print(f"\n===== BATCH SELESAI — {len(photos)} foto, "
          f"{dt / 60:.1f} menit ({dt / max(1, len(photos)):.1f} dtk/foto) =====")
    print(f"SR berhasil: {n_ok} foto-model, gagal: {n_fail}, "
          f"skip: {n_skip}")
    print(f"CSV: {out_csv}")
    _alarm("Batch SR selesai",
           f"{len(photos)} foto, {dt / 60:.1f} menit. CSV: {out_csv}")
    return 0



def run_measure_saved(args, _alarm):
    """MODE UKUR-ULANG (--saved-sr-dir): ukur RAW/Bicubic/SR dari crop
    SR yang SUDAH tersimpan (PNG, dari run --save-sr-dir
    --save-sr-format png) — TANPA upscale ulang, tanpa GPU, cepat.
    Dipakai sweep_segmentasi_sr.py: upscale mahal (EDSR/HAT/GAN)
    cuma sekali untuk semua config segmentasi; tiap config tinggal
    ukur ulang dari crop tersimpan. RAW/Bicubic dihitung dari foto
    (deteksi + crop ulang, cepat, CPU). Crop SR yang hilang untuk
    satu foto-model -> baris skip (bukan gagal total)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model = "realesrgan" if args.model == "real-esrgan" else args.model
    wanted = MODELS_ALL if model == "all" else [model]
    if "raw" not in wanted:
        wanted = ["raw"] + wanted
    edge = getattr(args, "edge", "otsu") or "otsu"
    seg_params = _seg_params_from_args(args)
    saved_dir = args.saved_sr_dir
    print(f"UKUR-ULANG dari crop tersimpan: {saved_dir}")
    print(f"tepi: {edge} | blur {seg_params['blur_type']} "
          f"{seg_params['blur_k']} | close {seg_params['close_k']} | "
          f"adaptive block {seg_params['adaptive_block']} "
          f"C {seg_params['adaptive_c']} | clahe clip "
          f"{seg_params['clahe_clip']}")
    photos = _collect_batch_photos(args)
    if not photos:
        print("Tidak ada foto: periksa --input-dir / --list / --photo-dir.")
        return 2
    n_total = len(photos)
    if args.sample is not None:
        import random
        rng = random.Random(args.seed)
        if args.sample < n_total:
            photos = rng.sample(photos, args.sample)
            print(f"--sample: {args.sample} foto acak dari {n_total} "
                  f"(seed {args.seed}).")
    out_csv = args.output
    if not out_csv:
        tag = os.path.splitext(os.path.basename(
            args.list or args.input_dir or "batch"))[0]
        out_csv = os.path.join(os.getcwd(), f"hasil_saved_{edge}_{tag}.csv")
    done, lolos_raw_csv = _done_in_csv(out_csv) if args.resume else (set(), {})
    if args.resume and done:
        print(f"--resume: {len(done)} baris foto-model sudah ada di CSV, "
              "dilewati.")
    print(f"UKUR-ULANG: {len(photos)} foto, model={wanted}, output={out_csv}")
    t0 = time.time()
    lolos_raw = dict(lolos_raw_csv)
    n_ok = n_fail = n_skip = 0
    for i, photo_path in enumerate(photos, 1):
        photo_file = os.path.basename(photo_path)
        need = [m for m in wanted if (photo_file, m) not in done]
        if not need:
            n_skip += 1
            continue
        img = cv2.imread(photo_path)
        if img is None:
            print(f"[{i}/{len(photos)}] {photo_file}: GAGAL baca — dilewati")
            n_fail += 1
            continue
        h, w = img.shape[:2]
        if args.mm_px is not None:
            mmpp = args.mm_px / (w / 3840.0)
        else:
            mmpp = MMPP_W_PLAT_4K / (w / 3840.0)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            holes, orient, det_info = detect_and_match(img)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(photos)}] {photo_file}: deteksi gagal "
                  f"({exc}) — dilewati")
            n_fail += 1
            continue
        crops = extract_crops(gray, holes)
        if len(crops) != 11:
            print(f"[{i}/{len(photos)}] {photo_file}: crop tidak lengkap "
                  f"({len(crops)}/11) — dilewati")
            n_fail += 1
            continue
        stem = os.path.splitext(photo_file)[0]
        t_p = time.time()
        if "raw" in need:
            measured, metrics, fits = measure_crops(
                crops, 1.0, mmpp, edge=edge, seg_params=seg_params)
            summ = summarize(measured)
            summ_fits = summarize_fits(fits)
            lolos_raw[photo_file] = summ["lolos"]
            append_csv(out_csv, photo_file, "raw", 1, measured, summ,
                       None, round(time.time() - t_p, 1),
                       res=resource_snapshot(), metrics=metrics, fits=fits,
                       summ_fits=summ_fits, edge=edge, seg_params=seg_params)
        if "bicubic" in need:
            up = {lid: cv2.resize(g, None, fx=SR_SCALE, fy=SR_SCALE,
                                  interpolation=cv2.INTER_CUBIC)
                  for lid, g in crops.items()}
            measured_b, metrics_b, fits_b = measure_crops(
                up, float(SR_SCALE), mmpp, edge=edge, seg_params=seg_params)
            summ_b = summarize(measured_b)
            summ_fits_b = summarize_fits(fits_b)
            append_csv(out_csv, photo_file, "bicubic", SR_SCALE,
                       measured_b, summ_b, lolos_raw.get(photo_file),
                       round(time.time() - t_p, 1),
                       res=resource_snapshot(), metrics=metrics_b,
                       fits=fits_b, summ_fits=summ_fits_b, edge=edge,
                       seg_params=seg_params)
            del up
        for m in ("edsr", "hat", "realesrgan"):
            if m not in need:
                continue
            up_gray = {}
            missing = []
            for lid in LIDS:
                p = os.path.join(saved_dir, f"{stem}__{lid}_{m}.png")
                g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if g is None:
                    missing.append(lid)
                else:
                    up_gray[lid] = g
            if missing:
                append_skip_row(out_csv, photo_file, m,
                                f"crop SR tersimpan hilang: {missing}",
                                round(time.time() - t_p, 1),
                                res=resource_snapshot(), edge=edge,
                                seg_params=seg_params)
                n_fail += 1
                continue
            measured, metrics, fits = measure_crops(
                up_gray, float(SR_SCALE), mmpp, edge=edge,
                seg_params=seg_params)
            summ = summarize(measured)
            summ_fits = summarize_fits(fits)
            append_csv(out_csv, photo_file, m, SR_SCALE, measured, summ,
                       lolos_raw.get(photo_file),
                       round(time.time() - t_p, 1),
                       res=resource_snapshot(), metrics=metrics,
                       fits=fits, summ_fits=summ_fits, edge=edge,
                       seg_params=seg_params)
            n_ok += 1
        if i % 50 == 0 or i == len(photos):
            print(f"[{i}/{len(photos)}] OK {n_ok}, gagal {n_fail}, "
                  f"skip {n_skip}", flush=True)
    dt = time.time() - t0
    print(f"\n===== UKUR-ULANG SELESAI — {len(photos)} foto, "
          f"{dt / 60:.1f} menit =====")
    print(f"SR berhasil: {n_ok} foto-model, gagal: {n_fail}, "
          f"skip: {n_skip}")
    print(f"CSV: {out_csv}")
    _alarm("Ukur-ulang selesai",
           f"{len(photos)} foto, {dt / 60:.1f} menit. CSV: {out_csv}")
    return 0


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Ukur SATU foto plat dengan SATU atau SEMUA model SR "
                    "(RAW, Bicubic, EDSR, HAT, Real-ESRGAN — semua x4, "
                    "diukur MIC_PY yang sama). Jawabannya: apakah SR "
                    "menaikkan foto 9/11 jadi 11/11?",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Contoh:\n"
               "  python ukur_satu_with_model.py --input foto.png\n"
               "  python ukur_satu_with_model.py --input foto.png --model edsr\n"
               "  python ukur_satu_with_model.py --input foto.png --output hasil.csv\n"
               "  python ukur_satu_with_model.py --input foto.png --offline\n"
               "     (tanpa unduh: SR hanya bila bobot sudah ada di laptop)\n"
               "Mode BATCH — bobot dimuat SEKALI untuk semua foto "
               "(jangan pakai loop `for` per foto, itu memuat ulang "
               "bobot tiap foto):\n"
               "  python ukur_satu_with_model.py --input-dir D:\\captures "
               "--model edsr --output hasil_edsr_7000.csv "
               "--mm-px 0.11592 --alarm\n"
               "  python ukur_satu_with_model.py --list foto_11per11.txt "
               "--photo-dir D:\\captures --model edsr "
               "--output hasil_edsr_11per11.csv --mm-px 0.11592\n"
               "  (tambah --resume untuk lanjut dari CSV yang sudah ada; "
               "--batch-size N = foto per panggilan engine, default 10)")
    ap.add_argument("--input", default=None,
                    help="path foto (png/jpg, 4K/2K/1080/720) — mode satu foto")
    ap.add_argument("--input-dir", default=None,
                    help="folder foto (semua *.png/*.jpg di dalamnya) — "
                         "mode batch, bobot dimuat sekali")
    ap.add_argument("--list", default=None,
                    help="file daftar foto (satu nama file per baris) — "
                         "mode batch; nama dicari di --photo-dir")
    ap.add_argument("--photo-dir", default=None,
                    help="folder foto untuk --list (default: folder file "
                         "list, atau folder kerja)")
    ap.add_argument("--batch-size", type=int, default=10,
                    help="foto per panggilan engine UI (default 10; "
                         "makin besar makin jarang muat bobot, tapi makin "
                         "besar RAM — 10 foto ~330 MB hasil SR di RAM)")
    ap.add_argument("--chunk-size", type=int, default=50,
                    help="foto per chunk streaming (default 50): tiap "
                         "chunk diproses tuntas lalu dibuang dari RAM. "
                         "Turunkan (mis. 20) bila RAM/VRAM masih mepet; "
                         "naikkan bila RAM lega. Anti OOM 6 Des 2026.")
    ap.add_argument("--sample", type=int, default=None,
                    help="mode batch: hanya ambil N foto ACAK dari daftar "
                         "(uji jalan / smoke test; pakai --seed supaya "
                         "acaknya bisa diulang)")
    ap.add_argument("--seed", type=int, default=0,
                    help="benih acak untuk --sample (default 0)")
    ap.add_argument("--save-sr-dir", default=None,
                    help="simpan crop hasil SR (x4) sebagai JPG "
                         "(<foto>__<lubang>_<model>.jpg) ke folder ini — "
                         "buat inspeksi visual tepi hasil SR. Tanpa ini, "
                         "crop SR hanya dipakai ukur lalu dibuang (itu "
                         "sebabnya dulu tidak ada file hasil SR).")
    ap.add_argument("--resume", action="store_true",
                    help="lewati foto yang sudah ada di CSV output "
                         "(photo_file + model) — lanjut run yang terputus")
    ap.add_argument("--prefer-clean", action="store_true",
                    help="di mode batch, pakai skripsi-clean dulu (model "
                         "dimuat sekali in-process) bila bobotnya ada; "
                         "default: UI engine dulu seperti mode satu foto")
    ap.add_argument("--model", default="all",
                    choices=["raw", "bicubic", "edsr", "hat", "realesrgan",
                             "real-esrgan", "all"],
                    help="model yang dijalankan (default: all = kelimanya)")
    ap.add_argument("--output", default=None,
                    help="CSV hasil (append; default: <nama-foto>_hasil.csv "
                         "di samping foto)")
    ap.add_argument("--sr-root", default=None,
                    help="root repo UI (berisi core/sr_engine) bila script "
                         "tidak di root repo; default: folder script ini")
    ap.add_argument("--sr-work-dir", default=None,
                    help="folder kerja engine SR (cache repo+bobot; "
                         "default: core/models/sr_engine_work bila ada, "
                         "kalau tidak <root-repo>/sr_work)")
    ap.add_argument("--clean-root", default=None,
                    help="root skripsi-clean (fallback EDSR/HAT/Real-ESRGAN; "
                         "default: dicari otomatis)")
    ap.add_argument("--offline", action="store_true",
                    help="jangan unduh apa pun: model SR hanya jalan bila "
                         "bobotnya sudah ada di laptop")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="batas waktu per model SR, detik (default: 1800)")
    ap.add_argument("--keep-work", action="store_true",
                    help="jangan hapus folder kerja sementara (crop + "
                         "hasil SR) setelah selesai")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    ap.add_argument("--mm-px", type=float, default=None,
                    help="mm/px kalibrasi w_plat (acuan lebar 4K) untuk "
                         "foto ini, mis. 0.08162 untuk 4L (dari calib.py); "
                         "default: otomatis dari lebar gambar dengan "
                         "kalib 10L 0.11592")
    ap.add_argument("--edge", default="otsu", choices=EDGES,
                    help="metode tepi untuk SEMUA pengukuran (default: "
                         "otsu; pilih satu per run — driver sweep "
                         "segmentasi mengulang per config)")
    ap.add_argument("--blur-k", type=int, default=5,
                    help="kernel blur baseline (skala 1, default 5; "
                         "di-scale otomatis: 5 -> 21 di skala 4)")
    ap.add_argument("--close-k", type=int, default=5,
                    help="kernel MORPH_CLOSE baseline (skala 1, default 5)")
    ap.add_argument("--blur-type", default="gaussian",
                    choices=["gaussian", "bilateral"],
                    help="jenis blur sebelum threshold/tepi (default: "
                         "gaussian)")
    ap.add_argument("--adaptive-block", type=int, default=101,
                    help="blockSize adaptive threshold (default 101)")
    ap.add_argument("--adaptive-c", type=float, default=5,
                    help="konstanta C adaptive threshold (default 5)")
    ap.add_argument("--clahe-clip", type=float, default=2.0,
                    help="clipLimit CLAHE (default 2.0)")
    ap.add_argument("--save-sr-format", default="jpg",
                    choices=["jpg", "png"],
                    help="format crop SR yang disimpan --save-sr-dir "
                         "(default jpg buat inspeksi visual; png lossless "
                         "buat ukur ulang --saved-sr-dir)")
    ap.add_argument("--saved-sr-dir", default=None,
                    help="MODE UKUR-ULANG: folder crop SR tersimpan "
                         "(PNG, dari run --save-sr-dir --save-sr-format "
                         "png) — ukur RAW/Bicubic/SR dari crop tersimpan "
                         "TANPA upscale ulang (cepat, tanpa GPU). "
                         "Dipakai sweep_segmentasi_sr.py supaya upscale "
                         "mahal cuma sekali untuk semua config segmentasi.")
    args = ap.parse_args()
    def _alarm(title, msg):
        if args.alarm and send_alarm is not None:
            send_alarm(title, msg)

    # --- mode ukur-ulang dari crop SR tersimpan (tanpa GPU) ---
    if args.saved_sr_dir and (args.input_dir or args.list):
        return run_measure_saved(args, _alarm)
    # --- mode batch: bobot dimuat sekali untuk semua foto ---
    if args.input_dir or args.list:
        return run_batch(args, _alarm)
    if not args.input:
        print("Pilih satu: --input <foto> (satu foto) atau --input-dir "
              "<folder> / --list <daftar.txt> (batch).")
        print("Contoh batch: python ukur_satu_with_model.py --input-dir "
              "D:\\captures --model edsr --output hasil_edsr_7000.csv "
              "--mm-px 0.11592 --alarm")
        return 2

    model = "realesrgan" if args.model == "real-esrgan" else args.model
    wanted = MODELS_ALL if model == "all" else [model]
    edge = getattr(args, "edge", "otsu") or "otsu"
    seg_params = _seg_params_from_args(args)
    print(f"tepi: {edge} | blur {seg_params['blur_type']} "
          f"{seg_params['blur_k']} | close {seg_params['close_k']}")
    photo_path = args.input
    photo_file = os.path.basename(photo_path)
    stem = os.path.splitext(photo_file)[0]
    out_csv = args.output or os.path.join(
        os.path.dirname(os.path.abspath(photo_path)), f"{stem}_hasil.csv")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()

    img = cv2.imread(photo_path)
    if img is None:
        print(f"GAGAL baca foto: {photo_path}")
        _alarm("Ukur foto dibatalkan", "Gagal baca foto.")
        return 2
    h, w = img.shape[:2]
    if args.mm_px is not None:
        mmpp = args.mm_px / (w / 3840.0)
    else:
        mmpp = MMPP_W_PLAT_4K / (w / 3840.0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"foto {photo_file} {w}x{h}  gray mean {gray.mean():.1f}  "
          f"mm/px w_plat {mmpp:.5f}"
          + ("  (override --mm-px)" if args.mm_px is not None else ""))

    # Cek GPU/CPU/RAM di awal (Eril: 'check gpu juga'; log pemakaian
    # CPU/GPU/RAM dicatat per model di CSV).
    print_resource_check()

    # Lokasi kode SR.
    repo_root, sr_engine_dir = locate_ui_engine(script_dir, args.sr_root)
    clean_root = locate_clean_root(script_dir, args.clean_root)
    work_dir = args.sr_work_dir or default_work_dir(repo_root, script_dir)
    print(f"UI engine: {sr_engine_dir or 'TIDAK DITEMUKAN'}")
    print(f"skripsi-clean: {clean_root or 'TIDAK DITEMUKAN'}")
    print(f"folder kerja SR: {work_dir}")

    # Deteksi + crop (sekali, dipakai semua model).
    try:
        holes, orient, det_info = detect_and_match(img)
    except Exception as exc:  # noqa: BLE001
        print(f"GAGAL deteksi 11/11: {exc}")
        append_skip_row(out_csv, photo_file, "SEMUA",
                        f"deteksi gagal: {exc}", round(time.time() - t0, 1))
        print(f"(dicatat di {out_csv})")
        _alarm("Ukur foto dibatalkan", "Deteksi 11/11 gagal.")
        return 1
    print(f"deteksi OK: {det_info}")
    crops = extract_crops(gray, holes)
    if len(crops) != 11:
        missing = [l for l in LIDS if l not in crops]
        print(f"GAGAL crop untuk: {missing}")
        append_skip_row(out_csv, photo_file, "SEMUA",
                        f"crop gagal: {missing}", round(time.time() - t0, 1))
        _alarm("Ukur foto dibatalkan", "Crop lubang tidak lengkap.")
        return 1

    work_tmp = tempfile.mkdtemp(prefix="ukur_model_", dir=script_dir)
    if args.keep_work:
        print(f"folder kerja sementara: {work_tmp}")

    results = {}   # model -> (measured, summ)
    lolos_raw = None
    try:
        for m in wanted:
            t_m = time.time()
            try:
                if m == "raw":
                    measured, metrics, fits = measure_crops(
                        crops, 1.0, mmpp, edge=edge, seg_params=seg_params)
                    summ = summarize(measured)
                    summ_fits = summarize_fits(fits)
                    lolos_raw = summ["lolos"]
                    print_model_table(photo_file, m, measured, summ, None,
                                      summ_fits)
                    res_m = resource_snapshot()
                    _print_res_line(m, res_m)
                    append_csv(out_csv, photo_file, m, 1, measured, summ,
                               None, round(time.time() - t_m, 1),
                               res=res_m, metrics=metrics, fits=fits,
                               summ_fits=summ_fits, edge=edge,
                               seg_params=seg_params)
                    results[m] = (measured, summ)
                elif m == "bicubic":
                    try:
                        up = {lid: cv2.resize(g, None, fx=SR_SCALE,
                                              fy=SR_SCALE,
                                              interpolation=cv2.INTER_CUBIC)
                              for lid, g in crops.items()}
                    except Exception as exc:  # noqa: BLE001
                        print(f"BICUBIC gagal: {exc}")
                        res_m = resource_snapshot()
                        append_skip_row(
                            out_csv, photo_file, m, f"bicubic gagal: {exc}",
                            round(time.time() - t_m, 1), res=res_m,
                            edge=edge, seg_params=seg_params)
                        continue
                    measured, metrics, fits = measure_crops(
                        up, float(SR_SCALE), mmpp, edge=edge,
                        seg_params=seg_params)
                    summ = summarize(measured)
                    summ_fits = summarize_fits(fits)
                    print_model_table(photo_file, m, measured, summ,
                                      lolos_raw, summ_fits)
                    res_m = resource_snapshot()
                    _print_res_line(m, res_m)
                    append_csv(out_csv, photo_file, m, SR_SCALE, measured,
                               summ, lolos_raw, round(time.time() - t_m, 1),
                               res=res_m, metrics=metrics, fits=fits,
                               summ_fits=summ_fits, edge=edge,
                               seg_params=seg_params)
                    _save_sr_crops(args.save_sr_dir, photo_file, m, up,
                                   getattr(args, "save_sr_format", "jpg"))
                    results[m] = (measured, summ)
                else:
                    up_gray, info = upscale_model(
                        m, crops, work_dir, sr_engine_dir, clean_root,
                        args.timeout, args.offline)
                    if up_gray is None:
                        print(f"\n=== {m.upper()} DILEWATI: {info} ===")
                        res_m = resource_snapshot()
                        append_skip_row(out_csv, photo_file, m, info,
                                        round(time.time() - t_m, 1),
                                        res=res_m, edge=edge,
                                        seg_params=seg_params)
                        continue
                    print(f"\n[{m.upper()} via {info}]")
                    measured, metrics, fits = measure_crops(
                        up_gray, float(SR_SCALE), mmpp, edge=edge,
                        seg_params=seg_params)
                    summ = summarize(measured)
                    summ_fits = summarize_fits(fits)
                    print_model_table(photo_file, m, measured, summ,
                                      lolos_raw, summ_fits)
                    res_m = resource_snapshot()
                    _print_res_line(m, res_m)
                    append_csv(out_csv, photo_file, m, SR_SCALE, measured,
                               summ, lolos_raw, round(time.time() - t_m, 1),
                               res=res_m, metrics=metrics, fits=fits,
                               summ_fits=summ_fits, edge=edge,
                               seg_params=seg_params)
                    _save_sr_crops(args.save_sr_dir, photo_file, m, up_gray,
                                   getattr(args, "save_sr_format", "jpg"))
                    results[m] = (measured, summ)
            except Exception as exc:  # noqa: BLE001
                print(f"\n=== {m.upper()} GAGAL (tidak menghentikan run): "
                      f"{type(exc).__name__}: {exc} ===")
                res_m = resource_snapshot()
                append_skip_row(out_csv, photo_file, m,
                                f"gagal: {type(exc).__name__}: {exc}",
                                round(time.time() - t_m, 1), res=res_m,
                                edge=edge, seg_params=seg_params)
                continue
    finally:
        if not args.keep_work:
            import shutil
            shutil.rmtree(work_tmp, ignore_errors=True)

    # Perbandingan akhir lawan RAW (foto yang sama).
    print(f"\n===== HASIL AKHIR — {photo_file} "
          f"({round(time.time() - t0, 1)} dtk) =====")
    if lolos_raw is None:
        print("RAW tidak jalan, jadi tidak ada pembanding.")
    else:
        print(f"RAW: lolos {lolos_raw}/11")
        for m in wanted:
            if m == "raw" or m not in results:
                continue
            s = results[m][1]
            d = s["lolos"] - lolos_raw
            kata = ("NAIK +%d -> SR MENAIKKAN" % d if d > 0 else
                    "TURUN %d -> SR MERUSAK" % d if d < 0 else
                    "SAMA — SR tidak mengubah")
            print(f"{m.upper()}: lolos {s['lolos']}/11 ({kata}; "
                  f"bias {s['bias']:+.4f}, MAE {s['mae']:.4f})")
    print(f"Hasil ditambah ke: {out_csv}")
    _bagian = []
    if lolos_raw is not None:
        _bagian.append("RAW %d/11" % lolos_raw)
    for m in wanted:
        if m != "raw" and m in results:
            _bagian.append("%s %d/11" % (m.upper(), results[m][1]["lolos"]))
    _alarm("Ukur foto selesai",
           " | ".join(_bagian) if _bagian else "Tidak ada model yang jalan.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
