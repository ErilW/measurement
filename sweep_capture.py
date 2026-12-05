#!/usr/bin/env python3
# ==============================================================================
# ATURAN MENGIKAT (Eril, 5 Des 2026, "mati la"):
# GT VMS HANYA untuk penilaian (scoring) — menghitung error, MAE, bias, SD,
# MaxAE, dan lolos SETELAH pengukuran selesai. GT TIDAK BOLEH memengaruhi:
# penerimaan foto, identifikasi lubang, penghentian sweep, pemilihan subset,
# atau variabel prediktor apa pun. TIDAK ADA scale2, scale3, atau koreksi
# yang difit ke GT dengan nama apa pun. Kolom bias/lolos di sweep_log.csv
# adalah HASIL PENILAIAN saja dan tidak boleh menggerakkan keputusan apa pun
# di script ini.
# ==============================================================================
"""Adaptive camera-parameter sweep + fast measurement untuk rig skripsi Eril.

Rig: webcam UGREEN 4K memotret plat baja 11 lubang dari tinggi 10L,
lampu backlight 24V yang BISA DIREDUPKAN lewat Arduino (PWM 0-255,
serial COM6 — sweep v2, 5 Des 2026). Tujuan: sweep parameter kamera
dan kecerahan lampu secara adaptif untuk menemukan kondisi pengukuran
yang paling bagus.

Parameter yang diubah: brightness (PWM lampu via Arduino), exposure,
focus, saturation, contrast.
Saturation DIKUNCI 0 dan contrast DIKUNCI 33 (default) — EDA v1
membuktikan keduanya TIDAK berpengaruh (r ~ 0); CLI --saturation /
--contrast hanya override darurat. Brightness (PWM) adalah dimensi
BARU v2: lampu di-set per level PWM lewat serial Arduino, ditunggu
0,5 detik sampai stabil, baru difoto.
Resolusi JUGA parameter kamera (seperti exposure/focus/saturation/
contrast) DAN loop terluar sweep: untuk tiap resolusi terpilih, kamera
di-set lebar/tingginya sekali, diverifikasi, lalu sweep brightness x
sat x contrast x exposure x focus penuh dijalankan di dalam resolusi itu.

Ground truth = VMS (SmartScope PT XYZ). GT dipakai HANYA untuk penilaian
(bias / lolos) SETELAH pengukuran selesai, TIDAK PERNAH untuk mengoreksi
hasil pengukuran, menerima/menolak foto, atau menghentikan sweep.
Identitas lubang L01..L11 ditentukan dari geometri/posisi saja
(pattern-match terhadap REF_CENTERS); diameter yang aneh adalah DATA,
bukan alasan menolak foto.

Ketajaman focus memakai varians Laplacian di ROI plat/lubang
(sharpness_roi, metrik utama); varians Laplacian seluruh frame
(sharpness_frame) hanya kolom sekunder. Bila ROI tidak bisa ditentukan
(plat/lubang tidak terdeteksi), fallback ke seluruh frame dan dicatat
di kolom sharpness_source.

Struktur sweep (luar ke dalam):
    resolusi (4K -> 2K -> 1080 -> 720, sesuai pilihan) ->
    brightness (PWM lampu via Arduino, default 8 level) ->
    saturation x contrast -> exposure (-1 turun sampai -9) -> focus
    (peak-find adaptif: mulai dari tengah, jalan naik lalu turun,
    berhenti setelah 2 langkah berturut-turut yang ketajamannya
    < 80% dari ketajaman terbaik arah itu).
    "1 nilai exposure = test focus + delta-nya".

Aturan berhenti exposure (PER kombinasi saturation x contrast, TANPA GT):
setelah satu nilai exposure selesai, kalau nilai itu "jelek" (deteksi
gagal — tidak ada satu pun foto yang menemukan 11 lubang — ATAU gray mean
< BAD_EXPOSURE_GRAY) selama 2 nilai exposure BERTURUT-TURUT, loop exposure
untuk kombinasi itu saja yang berhenti; sweep LANJUT ke kombinasi
(saturation, contrast) berikutnya. Bias/lolos TIDAK PERNAH dipakai untuk
keputusan berhenti (lihat aturan mengikat di atas file).

Setiap setting difoto --repeats kali (default 2); ulangan ke-r ditandai
_r{r} di nama file dan kolom repeat di log. Nama file:
{n}_{RES}_f{focus}_c{contrast}_s{sat}_e{exposure}_b{pwm}_r{rep}.png, misal
12_2K_f450_c33_s0_e-6_b128_r1.png (b128 = PWM lampu 128; file LAMA tanpa
tag _b berarti lampu 24V penuh tanpa kontrol PWM). File TANPA tag resolusi
dianggap 4K (kompatibel mundur: foto lama 4K tidak perlu diganti nama).
Log sweep_log.csv punya kolom `resolution` dan `brightness` per baris;
kunci resume mencakup resolusi DAN brightness, jadi setting 4K yang sudah
tercatat tidak difoto ulang saat menjalankan resolusi lain, dan sebaliknya,
dan level PWM yang sudah tercatat tidak difoto ulang. Opsi --shuffle
mengacak urutan kombinasi (saturation, contrast) dengan seed tetap
(default 20261205); urutan exposure di dalam satu kombinasi tetap turun
-1..-9 karena aturan berhenti adaptif bergantung pada urutan itu. Pilihan
resolusi: --resolutions (misal --resolutions 2K,720) atau daftar RESOLUTIONS
di config; tanpa argumen = semua empat resolusi (mode all-in). Pilihan
brightness: --brightness-levels (misal --brightness-levels 64,128,255);
tanpa argumen = 8 level default PWM_LEVELS. --no-arduino melewati kontrol
lampu (lampu 24V penuh, nama file tanpa tag _b, kolom brightness kosong)
— hanya untuk testing tanpa Arduino.

RESUME (penting, run 4K Eril 5 Des 02:07 — 412 foto, di-stop Ctrl+C):
log dir baru dibuat per run (D:/logs/time_HHMM/), jadi untuk MELANJUTKAN
run lama, jalankan run baru dengan --log-dir YANG SAMA dengan run lama
(misal --log-dir D:/logs/time_0148). Baris log lama TANPA kolom
resolution dan file foto lama TANPA tag resolusi dianggap 4K, dan
setting 4K yang sudah tercatat di-skip (tidak difoto ulang) — sisa 4K
+ ketiga resolusi lain yang jalan. Dry-run melaporkan berapa setting
yang akan di-skip dan dari log mana.

Script ini SELF-CONTAINED: semua fungsi ukur disalin ke file ini (dengan
atribusi sumber) supaya bisa jalan sendiri di laptop Windows tanpa
bergantung pada repo lain. Tidak ada impor dari tes_terang_10l atau
skripsi-clean.

Jalan di laptop Windows (Python + OpenCV + DirectShow):
    python sweep_capture.py
    python sweep_capture.py --dry-run
    python sweep_capture.py --help

MODE ALL-IN (default): menjalankan script TANPA argumen sama sekali
langsung menjalankan sweep FULL dengan semua nilai default dari konstanta
di atas script — tidak perlu setting satu-satu dulu. Yang dijalankan:
semua empat resolusi [(3840,2160,"4K"), (2560,1440,"2K"),
(1920,1080,"1080"), (1280,720,"720")], 8 level brightness PWM
[16, 32, 64, 96, 128, 160, 192, 255] lewat Arduino COM6 (baud 9600),
saturation [0] x contrast [33] (dikunci — EDA v1 membuktikan tidak
berpengaruh), semua exposure -1 turun sampai -9 (berhenti adaptif per
kombinasi setelah 2 exposure jelek berturut-turut: deteksi gagal /
gray < 10 — TANPA GT), focus peak-find adaptif per exposure (mulai dari
450, ketajaman diukur di ROI plat/lubang), setiap setting difoto 2 kali
(--repeats 2), fast measure MIC RAW per foto, output ke D:/captures +
D:/logs/time_{HHMM}/ (fallback C:/Users/NPC/Documents/skripsi/captures/
new_test bila D: tidak bisa ditulis), resume-safe, log CSV incremental.
Argumen CLI (--photo-dir, --log-dir, --max-photos, --dry-run,
--exposure-start, --focus-center, --repeats, --shuffle, --shuffle-seed,
--resolutions, --brightness-levels, --arduino-port, --arduino-baud,
--no-arduino, --saturation, --contrast)
HANYA override nilai default itu.
"""
import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
from datetime import datetime

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

import cv2
import numpy as np

# ===========================================================================
# KONSTANTA — ubah di sini untuk mengubah sweep (CLI hanya override darurat)
# ===========================================================================
CAMERA_INDEX = 0
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160

# RESOLUSI — dimensi sweep terluar DAN parameter kamera (Eril, 5 Des 2026).
# Urutan default = 4K dulu sampai siap, baru 2K, 720, 1080 — tapi urutan
# di daftar ini yang dipakai bila --resolutions tidak diisi; pilihan
# subset lewat CLI (--resolutions 2K / --resolutions 2K,720,1080) atau
# dengan mengedit daftar ini. File TANPA tag resolusi dianggap 4K.
# (lebar, tinggi, tag) — tag dipakai di nama file dan kolom log.
RESOLUTIONS = [(3840, 2160, "4K"), (2560, 1440, "2K"),
               (1920, 1080, "1080"), (1280, 720, "720")]
RESOLUTION_BY_TAG = {tag.upper(): (w, h, tag) for w, h, tag in RESOLUTIONS}

LIDS = ["L%02d" % i for i in range(1, 12)]

# GT VMS (SmartScope PT XYZ) — HANYA untuk penilaian, bukan koreksi.
GT_VMS = {"L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
          "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
          "L09": 5.163, "L10": 8.157, "L11": 12.089}

# mm/px kalibrasi dengan plat, 10L, 4K (dari ukur_satu_foto.py).
MMPP_W_PLAT_4K = 0.11591877043247223
# mm/px kalibrasi bawah (tanpa plat), 10L, 4K — dicatat untuk kelengkapan;
# fast measure di script ini memakai w_plat (lihat mmpp_for_width).
MMPP_BOTTOM_4K = 0.11607


def mmpp_for_width(width, calib="w_plat"):
    """mm/px untuk lebar frame apa pun, di-scale dari kalibrasi 4K.

    Logika yang sama dengan ukur_satu_foto.py: scale = width / 3840,
    mm/px = MMPP_4K / scale = MMPP_4K * 3840 / width. Makin kecil
    lebar frame, makin besar mm/px (satu px mencakup area lebih luas).
    Jangan pernah mengasumsikan 4K — selalu hitung dari lebar aktual."""
    base = MMPP_BOTTOM_4K if calib == "bottom" else MMPP_W_PLAT_4K
    return base * 3840.0 / float(width)

# Posisi lubang acuan di foto 4K (plat_001110_anotasi_GT_baru.json).
REF_CENTERS = {"L01": (2117, 602), "L02": (1461, 617), "L03": (1736, 710),
               "L04": (1967, 755), "L05": (1704, 902), "L06": (2175, 958),
               "L07": (1473, 991), "L08": (1907, 1043), "L09": (1688, 1300),
               "L10": (1439, 1324), "L11": (2137, 1339)}

CROP_FACTOR = 3.1  # sisi crop = 3.1 * diameter px lubang

# Sweep exposure: mulai dari -1, turun sampai -9 (batas luar, jangan lewati).
# (Dulu -13; diubah 5 Des 2026 atas perintah Eril 02:05 WIB: foto e-10
# sudah "literally nothing" — gelap total, tidak ada gunanya difoto.)
EXPOSURE_START = -1
EXPOSURE_MIN = -9

# Sweep focus (peak-find adaptif — angka 450 hanya titik awal, BUKAN patokan
# range; range ketemu dari sweep, dibatasi FOCUS_MIN..FOCUS_MAX).
FOCUS_CENTER = 450
FOCUS_STEP = 2
FOCUS_MIN = 0
FOCUS_MAX = 1000

# LANTAI KETAJAMAN focus walk (Eril, 5 Des 2026 02:06 WIB — "ga adaptive
# cok maah"): aturan stop 80% gagal di foto gelap karena sharpness_roi
# (varians Laplacian di ROI) mendekati nol dan isinya cuma noise — nilai
# noise tidak pernah 2x drop berturut-turut di bawah 80% dari terbaik,
# jadi walk jalan terus sampai habis range (full scan, misal e-10 turun
# 448->170 dan masih jalan). Lantai ini memotong jalan buntu itu:
# - kalau ketajaman di titik tengah saja sudah < lantai, focus walk
#   DILEWATI untuk exposure itu (cukup satu foto di focus tengah);
# - kalau dalam satu arah ketajaman < lantai 2 langkah berturut-turut,
#   arah itu berhenti (tidak ada sinyal tepi yang bisa dicari).
# Nilai default 3,0 — DITENTUKAN DARI DATA, bukan tebakan: run 4K Eril
# 5 Des 02:07 (412 foto, di-stop Ctrl+C) punya setting TERBAIK dengan
# sharp_roi = 10,6 (lolos 11/11, bias +0,0353 mm, gray 25,6, sat 0,
# contrast 33, exposure -7, focus 442), sementara foto gelap e-10
# ("literally nothing") sharpness-nya noise mendekati nol (~0-2).
# Lantai 3,0 duduk di antara keduanya: cukup rendah sehingga walk
# TIDAK di-skip di setting terbaik (10,6 > 3,0), cukup tinggi sehingga
# walk berhenti di foto gelap (noise ~0-2 < 3,0). JANGAN naikkan lantai
# di atas ~10 — setting terbaik ikut ke-skip. CARA MENYETEL dari
# sweep_log.csv: kalau walk berhenti / di-skip padahal foto masih cukup
# terang dan hasilnya masih bagus (lolos tinggi), TURUNKAN lantai (misal
# ke 1,5); kalau walk masih full scan di foto gelap, NAIKKAN lantai
# (misal ke 5,0 — tetap jauh di bawah 10,6). Ubah angka di sini saja.
FOCUS_SHARPNESS_FLOOR = 3.0
# Pengaman tambahan: langkah maksimum per arah focus walk. Walau aturan
# stop 80% dan lantai sama-sama gagal, walk tidak pernah jadi full scan:
# 25 langkah x step 2 = 50 unit focus per arah, cukup untuk melewati
# puncak yang wajar (rentang focus efektif di sweep sejauh ini puluhan
# unit, misal 440-490), tapi jauh dari full scan 0..1000.
FOCUS_MAX_STEPS_PER_DIR = 25

SAT_VALUES = [0]
CONTRAST_VALUES = [33]
# Saturation 0 + contrast 33 DIKUNCI sebagai default (EDA v1, 5 Des 2026):
# saturation dan contrast TIDAK berpengaruh pada bias (r ~ 0, koefisien
# ~0,000 di model terkontrol). Daftar lama [0, 255] / [33, 255] hanya
# membuang waktu (4x foto untuk nol informasi). Override darurat lewat
# CLI --saturation / --contrast (mis. --saturation 0,255).

# BRIGHTNESS — dimensi BARU sweep v2 (Eril, 5 Des 2026): kecerahan lampu
# backlight 24V diatur lewat Arduino (PWM 0-255, serial COM6, baud 9600
# — SAMA dengan sketch Arduino Eril: Serial.begin(9600), terima angka
# 0-255 + newline, analogWrite(9, nilai)). Level default 8 nilai,
# merentang gelap-terang (16 nyaris mati, 255 penuh). Level-level ini
# dipilih supaya rantai PWM -> gray_crop -> focus -> tepi -> error bisa
# dipetakan (target gray_crop 5-10 dari EDA v1 ada di sekitar PWM
# menengah, bukan di ujung). Override lewat --brightness-levels.
PWM_LEVELS = [16, 32, 64, 96, 128, 160, 192, 255]
ARDUINO_PORT = "COM6"
ARDUINO_BAUD = 9600
# Jeda setelah kirim PWM sebelum difoto: lampu + kamera butuh waktu
# stabil di kecerahan baru (diuji Eril: 0,5 detik cukup).
ARDUINO_SETTLE_SECONDS = 0.5

# Ambang "exposure jelek" (lihat aturan berhenti di docstring).
# TANPA GT: hanya deteksi gagal atau gray mean < BAD_EXPOSURE_GRAY.
# (Dulu ada BAD_BIAS = 0.5 mm berbasis |bias| vs GT — DIHAPUS 5 Des 2026
# karena melanggar aturan mengikat: GT hanya untuk scoring, bukan untuk
# keputusan berhenti. Bias/lolos tetap dihitung dan dicatat di log sebagai
# PENILAIAN saja.)
BAD_EXPOSURE_GRAY = 10.0

# Direktori foto & log (D: dulu, fallback C: bila D: tidak bisa ditulis).
CAPTURE_DIR_D = "D:/captures"
LOG_DIR_D = "D:/logs"
FALLBACK_PHOTO_DIR = "C:/Users/NPC/Documents/skripsi/captures/new_test"
FALLBACK_LOG_DIR = "C:/Users/NPC/Documents/skripsi/captures/new_test_logs"

# Berapa frame dibuang setelah ganti setting sebelum ambil foto.
DISCARD_FRAMES = 5
SETTLE_SECONDS = 0.3
CAPTURE_RETRIES = 3


class ArduinoError(Exception):
    """Error komunikasi Arduino (port tidak bisa dibuka / tulis gagal)."""


class ArduinoLamp:
    """Kontrol lampu backlight 24V lewat Arduino (serial, PWM 0-255).

    Protokol (SAMA dengan sketch Arduino Eril): kirim angka PWM 0-255
    + newline; sketch membaca dengan readStringUntil('\\n') lalu
    analogWrite(9, nilai). Baud HARUS sama dengan Serial.begin() di
    sketch (default 9600 — sketch Eril pakai 9600).

    Aturan gagal (mengikat): bila port tidak bisa dibuka, open() MELEMPAR
    ArduinoError — pemanggil HARUS berhenti, JANGAN sweep dengan lampu
    nyangkut di satu brightness tanpa ketahuan. Begitu juga bila tulis
    gagal di tengah sweep: set_pwm() melempar, sweep berhenti bersih.
    pyserial di-import di dalam open() supaya --dry-run dan --no-arduino
    tetap jalan di laptop yang belum pasang pyserial (pip install
    pyserial)."""

    def __init__(self, port=ARDUINO_PORT, baud=ARDUINO_BAUD,
                 settle_seconds=ARDUINO_SETTLE_SECONDS):
        self.port = port
        self.baud = baud
        self.settle_seconds = settle_seconds
        self.ser = None
        self.current = None

    def open(self):
        """Buka port serial. Lempar ArduinoError bila pyserial tidak ada
        atau port tidak bisa dibuka."""
        try:
            import serial
        except ImportError:
            raise ArduinoError(
                "pyserial tidak terpasang — pasang dulu: pip install pyserial")
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
        except Exception as exc:
            raise ArduinoError(
                "tidak bisa buka port Arduino %s (baud %d): %s — cek kabel "
                "USB, cek port di Device Manager (COM berapa), dan pastikan "
                "tidak ada program lain (Serial Monitor / Arduino IDE) yang "
                "memakai port itu" % (self.port, self.baud, exc))
        # Arduino reset saat port serial dibuka; beri waktu boot sebelum
        # perintah pertama dikirim.
        time.sleep(2.0)
        self.current = None

    def set_pwm(self, level):
        """Kirim PWM 0-255 + newline, tunggu lampu settle. Lempar
        ArduinoError bila tulis gagal. Level yang sama tidak dikirim
        ulang (hemat waktu + hindari kedip)."""
        level = int(level)
        if not 0 <= level <= 255:
            raise ArduinoError("PWM di luar 0-255: %r" % level)
        if self.ser is None:
            raise ArduinoError("port Arduino belum dibuka (panggil open() dulu)")
        if self.current == level:
            return
        try:
            self.ser.write(("%d\n" % level).encode("ascii"))
            self.ser.flush()
        except Exception as exc:
            raise ArduinoError("gagal kirim PWM %d ke %s: %s"
                               % (level, self.port, exc))
        self.current = level
        time.sleep(self.settle_seconds)

    def close(self):
        """Tutup port serial (tidak pernah melempar)."""
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:
            pass
        self.ser = None


def tol(gt):
    """Toleransi lolos (mm): <5 -> 0.05; 5-10 -> 0.1; >10 -> 0.2."""
    return 0.05 if gt < 5 else (0.1 if gt <= 10 else 0.2)


def snap90(deg):
    """Bulatkan sudut ke kelipatan 90 derajat terdekat (0/90/180/270)."""
    return int(round(deg / 90.0) * 90) % 360


# ===========================================================================
# FUNGSI UKUR — disalin dari ~/workspace/tes_terang_10l/ukur_satu_foto.py
# (yang di dalamnya menyalin mic.py + scale_params.py dari
# ~/workspace/skripsi-clean/src/ dan plate_detection.py dari skripsi_audit).
# Disalin apa adanya supaya script ini berdiri sendiri; GT di sini hanya
# dipakai untuk penilaian (bias/lolos), tidak pernah untuk koreksi.
# ===========================================================================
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
    """Ukur diameter MIC satu lubang. Kembalikan dict diameter_px, dll.

    scale=1.0 = foto RAW (kernel blur 5 / close 5 / min-area 30, sesuai
    aturan scale-aware: kernel di-scale dengan faktor upscale gambar).
    Diameter yang dikembalikan tetap dalam px domain gambar ini.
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


def detect_holes_dark(img):
    """Deteksi lubang foto GELAP. Otsu -> kontur terang terbesar = backlight
    -> anak gelap terbesar di dalamnya = plat -> deteksi lubang di dalam
    mask plat. Diverifikasi: 11/11 inlier pattern-match pada 16v."""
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
    return holes, "dark-hierarchy otsu=%.0f kandidat=%d" % (otsu, len(holes))


def match_hole_pattern(ref_centers, live_centers, ratio_tol=0.05):
    """Cocokkan dua pola pusat lubang tanpa poligon plat (affine dari segitiga
    acuan, lalu verifikasi jumlah inlier). Dipakai untuk menetapkan identitas
    L01..L11 pada lubang yang terdeteksi.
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

# ===========================================================================
# FAST MEASUREMENT — ukur satu frame langsung dari memori (tanpa simpan crop)
# ===========================================================================
def fast_measure(frame, mmpp):
    """Ukur satu frame, kembalikan dict hasil (bukan cuma print).

    Urutan deteksi: dark -> fullframe -> plate_roi. Foto diterima bila
    11 lubang terdeteksi + pattern-match 11/11 inlier (identitas L01..L11
    dari GEOMETRI/POSISI saja lewat match_hole_pattern). Diameter yang
    aneh adalah DATA, bukan alasan menolak foto — cross-check urutan
    diameter vs GT (rank_live/rank_gt) DIHAPUS 5 Des 2026 karena GT
    tidak boleh memengaruhi penerimaan foto (aturan mengikat di atas
    file). GT hanya dipakai untuk menghitung bias dan lolos SETELAH
    pengukuran selesai.

    Ketajaman: sharpness_roi (utama) = varians Laplacian di ROI plat /
    lubang; sharpness_frame (sekunder) = varians Laplacian seluruh frame.
    Bila ROI tidak bisa ditentukan, sharpness_roi fallback ke seluruh
    frame dan sharpness_source mencatatnya.

    Crop TIDAK disimpan di script ini (sweep harus cepat; crop dibuat
    nanti oleh measure_eda.py).

    Kembalikan:
        {"detected": bool, "n_holes": int, "gray": float,
         "sharpness_roi": float, "sharpness_frame": float,
         "sharpness_source": str, "bias": float|None, "lolos": int,
         "per_hole_bias": {lid: float|None}, "error": str|None,
         "orientation_deg": int|None}
    """
    out = {"detected": False, "n_holes": 0, "gray": 0.0, "sharpness_roi": 0.0,
           "sharpness_frame": 0.0, "sharpness_source": "",
           "bias": None, "lolos": 0,
           "per_hole_bias": {lid: None for lid in LIDS}, "error": None,
           "orientation_deg": None}
    try:
        if frame is None:
            out["error"] = "frame kosong (None)"
            return out
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        out["gray"] = float(gray.mean())
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        out["sharpness_frame"] = float(lap.var())
        out["sharpness_roi"] = out["sharpness_frame"]
        out["sharpness_source"] = "frame (fallback: ROI belum ditentukan)"
        scale = w / 3840.0
        ref_centers = [(REF_CENTERS[l][0] * scale, REF_CENTERS[l][1] * scale)
                       for l in LIDS]

        # Deteksi: dark dulu, lalu full-frame, lalu plate ROI.
        holes, _det_info = detect_holes_dark(frame)
        if len(holes) < 11:
            holes = detect_holes_full_frame(frame)
        if len(holes) < 11:
            det = detect_plate_and_holes(frame)
            holes = det.get("holes", [])
        out["n_holes"] = len(holes)

        # ROI ketajaman: kotak pembatas lubang yang terdeteksi (pusat lubang
        # +/- radius), atau bounding box plat bila tidak ada lubang.
        # Varians Laplacian dihitung dari laplacian yang sama dengan frame.
        roi = None
        roi_source = None
        if holes:
            cx = np.array([hh["center"][0] for hh in holes])
            cy = np.array([hh["center"][1] for hh in holes])
            rr = np.array([hh.get("radius", 0.0) for hh in holes])
            pad = float(rr.max()) if len(rr) else 0.0
            x0 = max(0, int(np.floor(cx.min() - pad)))
            y0 = max(0, int(np.floor(cy.min() - pad)))
            x1 = min(w, int(np.ceil(cx.max() + pad)))
            y1 = min(h, int(np.ceil(cy.max() + pad)))
            if x1 > x0 and y1 > y0:
                roi = (x0, y0, x1, y1)
                roi_source = "hole_bbox"
        if roi is None:
            _mask, _contour, bbox = find_plate_roi(gray)
            if bbox is not None:
                x, y, bw, bh = (int(v) for v in bbox)
                if bw > 0 and bh > 0:
                    roi = (x, y, min(w, x + bw), min(h, y + bh))
                    roi_source = "plate_bbox"
        if roi is not None:
            x0, y0, x1, y1 = roi
            out["sharpness_roi"] = float(lap[y0:y1, x0:x1].var())
            out["sharpness_source"] = roi_source
        else:
            out["sharpness_source"] = "frame (fallback: plat/lubang tidak terdeteksi)"

        if len(holes) < 11:
            out["error"] = "deteksi gagal: %d/11 lubang" % len(holes)
            return out

        live = [tuple(hh["center"]) for hh in holes]
        pat = match_hole_pattern(ref_centers, live)
        if pat is None or pat["inliers"] != 11:
            out["error"] = "pattern-match gagal: %s" % (
                ("inliers=%d" % pat["inliers"]) if pat else "None")
            return out

        # TIDAK ADA cross-check urutan diameter vs GT di sini (dihapus
        # 5 Des 2026): identitas lubang dari posisi saja, diameter aneh
        # tetap diukur dan dicatat sebagai data. GT hanya untuk bias/lolos
        # di bawah, SETELAH pengukuran selesai.

        # Orientasi plat (info saja, dari affine ref -> live).
        try:
            src = np.array(ref_centers, dtype=np.float64)
            dst = np.array([live[pat["mapping"][i]] for i in range(11)],
                           dtype=np.float64)
            A = np.column_stack([src, np.ones(11)])
            coef, _res, _rank, _sv = np.linalg.lstsq(A, dst, rcond=None)
            M = coef[:2, :].T
            ang = math.degrees(math.atan2(M[1, 0], M[0, 0]))
            out["orientation_deg"] = snap90(ang)
        except Exception:
            out["orientation_deg"] = None

        # Ukur tiap lubang: crop di sekitar pusat live, MIC (scale=1.0).
        biases = []
        mic_failures = []
        for i, lid in enumerate(LIDS):
            hh = holes[pat["mapping"][i]]
            cx, cy = hh["center"]
            d_px = 2.0 * hh["radius"]
            side = int(round(CROP_FACTOR * d_px))
            x0 = int(round(cx - side / 2))
            y0 = int(round(cy - side / 2))
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(gray.shape[1], x0 + side), min(gray.shape[0], y0 + side)
            crop = gray[y0c:y1c, x0c:x1c]
            if crop.size == 0:
                mic_failures.append(lid)
                continue
            res = measure_hole_mic(crop, scale=1.0)
            if "diameter_px" not in res or not math.isfinite(res["diameter_px"]):
                mic_failures.append(lid)
                continue
            d_mm = float(res["diameter_px"]) * mmpp
            bias = d_mm - GT_VMS[lid]
            out["per_hole_bias"][lid] = bias
            biases.append(bias)
            if abs(bias) <= tol(GT_VMS[lid]):
                out["lolos"] += 1
        out["detected"] = True
        if biases:
            out["bias"] = float(np.mean(biases))
        if mic_failures:
            out["error"] = "MIC gagal: %s" % ",".join(mic_failures)
        return out
    except Exception as exc:  # ukur tidak boleh mematikan sweep
        out["error"] = "fast_measure error: %s: %s" % (type(exc).__name__, exc)
        return out


# ===========================================================================
# INFRA SWEEP — root, nama file, resume, logging
# ===========================================================================
LOG_COLUMNS = ["timestamp", "n", "resolution", "photo_file", "repeat", "sat", "contrast",
               "exposure", "exposure_readback", "brightness", "focus", "focus_readback",
               "sat_readback", "contrast_readback", "gray", "sharpness_roi",
               "sharpness_frame", "sharpness_source", "detected",
               "n_holes", "bias", "lolos", "per_hole_bias_json", "error"]


class CapReached(Exception):
    """Dilempar saat --max-photos tercapai: berhenti bersih, bukan error."""


class StopSweep(Exception):
    """Dilempar saat aturan berhenti exposure terpenuhi."""


def _probe_writable(path):
    """Coba buat dir + tulis-baca file probe kecil. True bila berhasil."""
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, "probe.txt")
        with open(probe, "w") as f:
            f.write("ok")
        with open(probe, "r") as f:
            ok = f.read() == "ok"
        try:
            os.remove(probe)
        except OSError:
            pass
        return ok
    except Exception:
        return False


def resolve_root(default_dir, fallback_dir):
    """Pilih root: default (D:) bila bisa ditulis, kalau tidak fallback (C:).

    Kembalikan (path_terpilih, "default"|"fallback")."""
    if _probe_writable(default_dir):
        return default_dir, "default"
    os.makedirs(fallback_dir, exist_ok=True)
    return fallback_dir, "fallback"


def next_photo_index(photo_dir):
    """Index berikutnya = angka awal terbesar di nama file + 1.

    Angka awal = bagian sebelum underscore pertama (mis. '12_f466_...').
    Bila dir kosong / tidak ada angka, mulai dari 1."""
    best = 0
    try:
        for name in os.listdir(photo_dir):
            head = name.split("_", 1)[0]
            if head.isdigit():
                best = max(best, int(head))
    except OSError:
        pass
    return best + 1


def photo_filename(n, res_tag, focus, contrast, sat, exposure, brightness=None, rep=1):
    """{n}_{RES}_f{focus}_c{contrast}_s{sat}_e{exposure}_b{pwm}_r{rep}.png —
    misal 12_2K_f450_c33_s0_e-6_b128_r1.png. brightness=None (tanpa Arduino /
    foto v1) -> tanpa tag _b, format v1: 12_2K_f450_c33_s0_e-6_r1.png.
    Tidak pernah menimpa foto yang sudah ada (panggil unique_photo_path).
    File lama TANPA tag resolusi dianggap 4K (kompatibel mundur)."""
    if brightness is None:
        return "%d_%s_f%d_c%d_s%d_e%d_r%d.png" % (n, res_tag, focus, contrast, sat, exposure, rep)
    return "%d_%s_f%d_c%d_s%d_e%d_b%d_r%d.png" % (n, res_tag, focus, contrast, sat, exposure, brightness, rep)


def unique_photo_path(photo_dir, n, res_tag, focus, contrast, sat, exposure, brightness=None, rep=1):
    """Path foto yang dijamin belum ada; n dinaikkan sampai bebas."""
    while True:
        name = photo_filename(n, res_tag, focus, contrast, sat, exposure, brightness, rep)
        path = os.path.join(photo_dir, name)
        if not os.path.exists(path):
            return path, name, n
        n += 1


def parse_resolutions(value):
    """Ubah --resolutions (misal "2K,720" / "2k" / "1080") jadi daftar
    (lebar, tinggi, tag) dari RESOLUTIONS. Case-insensitive; tag yang
    tidak dikenal -> ValueError dengan pesan yang menyebut tag benar.
    None / string kosong -> semua resolusi di config (mode all-in)."""
    if value is None or not str(value).strip():
        return list(RESOLUTIONS)
    out = []
    for raw in str(value).split(","):
        tag = raw.strip().upper()
        if not tag:
            continue
        if tag not in RESOLUTION_BY_TAG:
            raise ValueError(
                "resolusi tidak dikenal: %r (yang dikenal: %s)"
                % (raw.strip(), ", ".join(t for _w, _h, t in RESOLUTIONS)))
        out.append(RESOLUTION_BY_TAG[tag])
    if not out:
        return list(RESOLUTIONS)
    # Hapus duplikat, pertahankan urutan yang diminta.
    seen, dedup = set(), []
    for item in out:
        if item[2] not in seen:
            seen.add(item[2])
            dedup.append(item)
    return dedup


def load_logged(log_csv_path):
    """Baca sweep_log.csv yang sudah ada -> dict kunci setting -> baris.

    Kunci = (resolution, brightness, sat, contrast, exposure, focus, repeat) —
    resolusi DAN brightness MASUK kunci resume, jadi setting 4K yang sudah
    tercatat tidak difoto ulang saat menjalankan resolusi lain, dan
    sebaliknya, dan level PWM yang sudah tercatat tidak difoto ulang.
    Baris / log lama TANPA kolom resolution (dan file foto lama tanpa
    tag resolusi) dianggap 4K; baris TANPA kolom brightness (log v1 /
    foto tanpa tag _b) dianggap brightness=None (lampu 24V penuh tanpa
    kontrol PWM) — kunci None TIDAK PERNAH sama dengan kunci PWM angka,
    jadi sweep v2 tidak meng-skip foto v1 sebagai "sudah dikerjakan" di
    level PWM tertentu (kondisi lampunya memang beda). Hanya baris yang
    punya photo_file (foto benar-benar tersimpan) yang dianggap sudah
    dikerjakan — baris gagal capture TIDAK di-skip saat resume (boleh
    dicoba lagi). Log lama tanpa kolom repeat / sharpness_roi tetap
    dibaca: repeat dianggap 1, sharpness_roi diambil dari kolom
    sharpness lama bila ada."""
    logged = {}
    try:
        if not os.path.exists(log_csv_path):
            return logged
        with open(log_csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    if not (row.get("photo_file") or "").strip():
                        continue
                    rep = int(float(row["repeat"])) if row.get("repeat") not in (None, "") else 1
                    res_tag = (row.get("resolution") or "").strip().upper() or "4K"
                    if res_tag not in RESOLUTION_BY_TAG:
                        # Tag asing di log lama: tetap dibaca sebagai 4K
                        # supaya tidak crash; foto aslinya tetap aman.
                        res_tag = "4K"
                    bri_raw = row.get("brightness")
                    brightness = (int(float(bri_raw)) if bri_raw not in (None, "")
                                  else None)
                    key = (res_tag, brightness, int(float(row["sat"])), int(float(row["contrast"])),
                           int(float(row["exposure"])), int(float(row["focus"])), rep)
                    if row.get("sharpness_roi") not in (None, ""):
                        sharp_roi = float(row["sharpness_roi"])
                    elif row.get("sharpness") not in (None, ""):
                        sharp_roi = float(row["sharpness"])
                    else:
                        sharp_roi = 0.0
                    if row.get("sharpness_frame") not in (None, ""):
                        sharp_frame = float(row["sharpness_frame"])
                    else:
                        sharp_frame = sharp_roi
                    logged[key] = {
                        "resolution": key[0],
                        "brightness": key[1],
                        "sat": key[2], "contrast": key[3],
                        "exposure": key[4], "focus": key[5],
                        "repeat": key[6],
                        "sharpness_roi": sharp_roi,
                        "sharpness_frame": sharp_frame,
                        "sharpness_source": row.get("sharpness_source") or "",
                        "gray": float(row["gray"]) if row.get("gray") not in (None, "") else 0.0,
                        "detected": (row.get("detected") or "").strip().lower() in ("true", "1", "ya"),
                        "bias": float(row["bias"]) if row.get("bias") not in (None, "") else None,
                        "lolos": int(float(row["lolos"])) if row.get("lolos") not in (None, "") else 0,
                        "n_holes": int(float(row["n_holes"])) if row.get("n_holes") not in (None, "") else 0,
                        "error": row.get("error") or None,
                        "photo_file": row.get("photo_file") or "",
                    }
                except (KeyError, ValueError, TypeError):
                    continue
    except OSError:
        pass
    return logged


class RunLog:
    """Sweep log CSV (append + flush per baris) + run_log.txt manusiawi."""

    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.csv_path = os.path.join(log_dir, "sweep_log.csv")
        self.txt_path = os.path.join(log_dir, "run_log.txt")
        # Migrasi header log lama (tanpa kolom resolution / brightness):
        # tulis ulang file yang sama dengan header baru, baris lama diberi
        # resolution="4K" (file foto lama tanpa tag memang 4K) dan
        # brightness="" (log v1 tidak mencatat PWM — lampunya 24V penuh).
        # HANYA kolom yang memang tidak ada yang diberi default; kolom
        # yang sudah ada dibiarkan apa adanya. Tanpa ini, baris baru
        # (24 kolom) akan bergeser terhadap header lama dan merusak
        # pembacaan resume. Hanya file log yang ditulis ulang — foto
        # tidak pernah disentuh.
        try:
            if os.path.exists(self.csv_path) and os.path.getsize(self.csv_path) > 0:
                with open(self.csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    old_rows = list(reader)
                    old_fields = reader.fieldnames or []
                if "resolution" not in old_fields or "brightness" not in old_fields:
                    with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
                        w.writeheader()
                        for r in old_rows:
                            clean = {c: (r.get(c) or "") for c in LOG_COLUMNS}
                            if "resolution" not in old_fields:
                                clean["resolution"] = "4K"
                            w.writerow(clean)
        except OSError:
            pass
        self._csv_file = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=LOG_COLUMNS)
        if os.path.getsize(self.csv_path) == 0:
            self._writer.writeheader()
            self._csv_file.flush()

    def write_row(self, row):
        """Tulis SATU baris + flush. Tidak pernah melempar (log gagal pun
        sweep jalan terus; error dicatat ke run_log.txt bila bisa)."""
        try:
            clean = {c: ("" if row.get(c) is None else row.get(c)) for c in LOG_COLUMNS}
            self._writer.writerow(clean)
            self._csv_file.flush()
        except Exception as exc:
            self.line("LOG CSV GAGAL: %s: %s" % (type(exc).__name__, exc))

    def line(self, text):
        """Satu baris ke run_log.txt (append + flush)."""
        try:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.txt_path, "a", encoding="utf-8") as f:
                f.write("[%s] %s\n" % (stamp, text))
        except Exception:
            pass

    def close(self):
        try:
            self._csv_file.close()
        except Exception:
            pass


# ===========================================================================
# KAMERA
# ===========================================================================
def open_camera():
    """Buka kamera DirectShow (resolusi di-set per resolusi nanti oleh
    Sweeper.set_resolution, bukan di sini). Kembalikan cam, atau None
    bila tidak bisa dibuka sama sekali (pemanggil exit(0) dengan pesan
    jelas)."""
    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cam.isOpened():
        return None
    try:
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual exposure
    except Exception:
        pass
    return cam


def set_camera_resolution(cam, width, height):
    """Set lebar/tinggi kamera sekali untuk satu resolusi sweep, lalu
    verifikasi dengan cam.get. Kembalikan (ok, w_aktual, h_aktual).
    Kamera yang menolak ukuran yang diminta (misal driver hanya
    mengizinkan 4K) akan ketahuan di sini, sebelum satu foto pun
    diambil di resolusi itu."""
    try:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        # Buang beberapa frame supaya perubahan ukuran benar-benar
        # diterapkan driver sebelum dibaca balik.
        for _ in range(DISCARD_FRAMES):
            try:
                cam.read()
            except Exception:
                pass
        w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception:
        return False, 0, 0
    return (w == width and h == height), w, h


def check_resolution(cam, width=FRAME_WIDTH, height=FRAME_HEIGHT):
    """Verifikasi resolusi aktual == width x height yang diminta.
    Kembalikan (ok, w, h)."""
    try:
        w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception:
        return False, 0, 0
    return (w == width and h == height), w, h


def capture_frame(cam, sat, contrast, exposure, focus, width=FRAME_WIDTH,
                  height=FRAME_HEIGHT):
    """Set parameter -> baca balik -> settle -> buang frame -> ambil foto.

    Kembalikan (frame_atau_None, readbacks_dict, error_str_atau_None).
    Frame None / ukuran salah setelah 3x coba = error, bukan abort.
    width/height = ukuran frame yang diharapkan di resolusi aktif."""
    readbacks = {"exposure": None, "focus": None, "sat": None, "contrast": None}
    try:
        cam.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        cam.set(cv2.CAP_PROP_FOCUS, float(focus))
        cam.set(cv2.CAP_PROP_SATURATION, float(sat))
        cam.set(cv2.CAP_PROP_CONTRAST, float(contrast))
        readbacks["exposure"] = cam.get(cv2.CAP_PROP_EXPOSURE)
        readbacks["focus"] = cam.get(cv2.CAP_PROP_FOCUS)
        readbacks["sat"] = cam.get(cv2.CAP_PROP_SATURATION)
        readbacks["contrast"] = cam.get(cv2.CAP_PROP_CONTRAST)
        time.sleep(SETTLE_SECONDS)
        for _ in range(DISCARD_FRAMES):
            try:
                cam.read()
            except Exception:
                pass
        last_err = "tidak ada frame dari kamera"
        for _attempt in range(CAPTURE_RETRIES):
            ok, frame = cam.read()
            if ok and frame is not None and frame.shape[1] == width \
                    and frame.shape[0] == height:
                return frame, readbacks, None
            if frame is None:
                last_err = "frame None (percobaan %d/%d)" % (_attempt + 1, CAPTURE_RETRIES)
            elif not ok:
                last_err = "cam.read() gagal (percobaan %d/%d)" % (_attempt + 1, CAPTURE_RETRIES)
            else:
                last_err = "ukuran frame salah: %s (minta %dx%d)" % (
                    (frame.shape[1], frame.shape[0]), width, height)
        return None, readbacks, last_err
    except Exception as exc:
        return None, readbacks, "capture error: %s: %s" % (type(exc).__name__, exc)


# ===========================================================================
# SWEEP
# ===========================================================================
class Sweeper:
    """Satu run sweep: pegang kamera, log, hitungan, dan aturan berhenti."""

    def __init__(self, cam, photo_dir, runlog, logged, max_photos, arduino=None):
        self.cam = cam
        self.photo_dir = photo_dir
        self.runlog = runlog
        self.logged = logged  # kunci setting -> hasil lama (resume)
        self.max_photos = max_photos
        self.arduino = arduino  # ArduinoLamp atau None (--no-arduino)
        # Brightness aktif saat ini (PWM 0-255, atau None bila lampu tidak
        # dikontrol). Di-set oleh run() lewat set_brightness() sebelum
        # sweep di satu level PWM dimulai; measure_combo memakainya untuk
        # kunci resume, nama file, dan kolom log.
        self.brightness = None
        self.photos_taken = 0
        self.next_n = next_photo_index(photo_dir)
        self.results = []  # semua hasil (lama + baru), untuk summary
        for _key, old in logged.items():
            self.results.append(dict(old))
        self.error_count = 0
        # Resolusi aktif saat ini (di-set per resolusi oleh run() lewat
        # set_resolution, sebelum sweep di resolusi itu dimulai).
        self.resolution = "4K"
        self.width = FRAME_WIDTH
        self.height = FRAME_HEIGHT

    def set_resolution(self, width, height, res_tag):
        """Set kamera ke satu resolusi (loop terluar sweep) dan verifikasi.
        Kembalikan True bila kamera benar-benar jalan di ukuran itu.
        Gagal -> False (run() melewati resolusi itu dan lanjut ke
        resolusi berikutnya, bukan abort seluruh sweep)."""
        ok, w, h = set_camera_resolution(self.cam, width, height)
        if ok:
            self.resolution, self.width, self.height = res_tag, width, height
            self.runlog.line("Resolusi %s (%dx%d) OK — sweep resolusi ini dimulai."
                             % (res_tag, width, height))
        else:
            self.runlog.line("Resolusi %s (%dx%d) GAGAL (kamera jalan %dx%d) — "
                             "resolusi ini dilewati." % (res_tag, width, height, w, h))
        return ok

    def set_brightness(self, pwm):
        """Set lampu ke satu level PWM (loop brightness). Tanpa Arduino
        (pwm None) -> brightness dicatat None, lampu dibiarkan apa adanya
        (24V penuh). ArduinoError DIBIARKAN naik ke run() — run()
        menghentikan sweep bersih, JANGAN sweep dengan lampu nyangkut di
        level yang salah tanpa ketahuan."""
        if pwm is None:
            self.brightness = None
            return
        if self.arduino is None:
            self.brightness = None
            return
        self.arduino.set_pwm(pwm)
        self.brightness = pwm
        self.runlog.line("Brightness PWM %d di-set (Arduino %s)."
                         % (pwm, self.arduino.port))

    # -- satu kombinasi setting -------------------------------------------
    def measure_combo(self, sat, contrast, exposure, focus, rep=1):
        """Ukur satu kombinasi (ulangan ke-rep) di resolusi aktif.
        Kembalikan dict hasil (selalu, kecuali cap tercapai -> lempar
        CapReached). Kombinasi yang sudah ada di log (resume) dipakai
        ulang tanpa motret lagi. Kunci resume mencakup resolusi DAN
        brightness."""
        key = (self.resolution, self.brightness, sat, contrast, exposure, focus, rep)
        if key in self.logged:
            res = dict(self.logged[key])
            res["resumed"] = True
            res["resolution"] = self.resolution
            res["brightness"] = self.brightness
            res["sat"], res["contrast"] = sat, contrast
            res["exposure"], res["focus"] = exposure, focus
            res["repeat"] = rep
            self.results.append(res)
            return res
        if self.photos_taken >= self.max_photos:
            raise CapReached()
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = {"timestamp": stamp, "n": "", "resolution": self.resolution,
               "photo_file": "", "repeat": rep,
               "sat": sat, "contrast": contrast, "exposure": exposure,
               "exposure_readback": "", "brightness": self.brightness,
               "focus": focus, "focus_readback": "",
               "sat_readback": "", "contrast_readback": "", "gray": "",
               "sharpness_roi": "", "sharpness_frame": "",
               "sharpness_source": "", "detected": False, "n_holes": 0,
               "bias": "", "lolos": 0, "per_hole_bias_json": "{}", "error": ""}
        try:
            frame, rb, cap_err = capture_frame(
                self.cam, sat, contrast, exposure, focus,
                self.width, self.height)
            row["exposure_readback"] = rb.get("exposure")
            row["focus_readback"] = rb.get("focus")
            row["sat_readback"] = rb.get("sat")
            row["contrast_readback"] = rb.get("contrast")
            if frame is None:
                row["error"] = cap_err or "capture gagal"
                self.error_count += 1
                self.runlog.write_row(row)
                self.runlog.line("CAPTURE GAGAL res=%s b=%s sat=%d c=%d e=%d f=%d r=%d: %s"
                                 % (self.resolution, self.brightness, sat, contrast, exposure, focus, rep, row["error"]))
                res = {"resolution": self.resolution,
                       "brightness": self.brightness,
                       "sat": sat, "contrast": contrast, "exposure": exposure,
                       "focus": focus, "repeat": rep,
                       "sharpness_roi": 0.0, "sharpness_frame": 0.0,
                       "sharpness_source": "", "gray": 0.0, "detected": False,
                       "bias": None, "lolos": 0, "n_holes": 0,
                       "error": row["error"], "resumed": False}
                self.results.append(res)
                return res
            # mm/px di-scale dari lebar frame AKTUAL (bukan asumsi 4K):
            # 4K -> 0.11592, 2K -> 0.17388, 1080 -> 0.23184, 720 -> 0.34776.
            mmpp = mmpp_for_width(frame.shape[1])
            try:
                meas = fast_measure(frame, mmpp)
            except Exception as exc:  # jaga-jaga lapis kedua
                meas = {"detected": False, "n_holes": 0, "gray": 0.0,
                        "sharpness_roi": 0.0, "sharpness_frame": 0.0,
                        "sharpness_source": "", "bias": None, "lolos": 0,
                        "per_hole_bias": {lid: None for lid in LIDS},
                        "error": "fast_measure error: %s" % exc}
            # Simpan foto (jangan pernah timpa yang sudah ada).
            try:
                path, name, n_used = unique_photo_path(
                    self.photo_dir, self.next_n, self.resolution,
                    focus, contrast, sat, exposure, self.brightness, rep)
                ok_save = cv2.imwrite(path, frame)
                if ok_save:
                    self.next_n = n_used + 1
                    self.photos_taken += 1
                    row["n"] = n_used
                    row["photo_file"] = name
                else:
                    row["error"] = (meas.get("error") or "") + " | simpan foto gagal"
            except Exception as exc:
                row["error"] = (meas.get("error") or "") + " | simpan foto error: %s" % exc
            row["gray"] = meas["gray"]
            row["sharpness_roi"] = meas["sharpness_roi"]
            row["sharpness_frame"] = meas["sharpness_frame"]
            row["sharpness_source"] = meas.get("sharpness_source") or ""
            row["detected"] = meas["detected"]
            row["n_holes"] = meas["n_holes"]
            row["bias"] = meas["bias"]
            row["lolos"] = meas["lolos"]
            row["per_hole_bias_json"] = json.dumps(meas["per_hole_bias"])
            if not row["error"]:
                row["error"] = meas.get("error") or ""
            if row["error"]:
                self.error_count += 1
            res = {"resolution": self.resolution,
                   "brightness": self.brightness,
                   "sat": sat, "contrast": contrast, "exposure": exposure,
                   "focus": focus, "repeat": rep,
                   "sharpness_roi": meas["sharpness_roi"],
                   "sharpness_frame": meas["sharpness_frame"],
                   "sharpness_source": meas.get("sharpness_source") or "",
                   "gray": meas["gray"],
                   "detected": meas["detected"], "bias": meas["bias"],
                   "lolos": meas["lolos"], "n_holes": meas["n_holes"],
                   "error": row["error"] or None,
                   "photo_file": row["photo_file"], "resumed": False}
            self.runlog.write_row(row)
            self.runlog.line("%s b=%s gray=%.1f sharp_roi=%.1f sharp_frame=%.1f det=%s n=%d bias=%s lolos=%d/11%s"
                             % (row["photo_file"] or "(tanpa foto)",
                                self.brightness,
                                meas["gray"], meas["sharpness_roi"],
                                meas["sharpness_frame"], meas["detected"],
                                meas["n_holes"],
                                ("%.4f" % meas["bias"]) if meas["bias"] is not None else "-",
                                meas["lolos"],
                                (" ERR " + row["error"]) if row["error"] else ""))
            if row["photo_file"]:
                self.logged[key] = {"resolution": self.resolution,
                                    "brightness": self.brightness,
                                    "sharpness_roi": meas["sharpness_roi"],
                                    "sharpness_frame": meas["sharpness_frame"],
                                    "sharpness_source": meas.get("sharpness_source") or "",
                                    "gray": meas["gray"],
                                    "detected": meas["detected"],
                                    "bias": meas["bias"],
                                    "lolos": meas["lolos"],
                                    "n_holes": meas["n_holes"],
                                    "error": row["error"] or None,
                                    "photo_file": row["photo_file"]}
            self.results.append(res)
            return res
        except CapReached:
            raise
        except Exception as exc:
            # Satu kombinasi jelek tidak boleh mematikan sweep.
            row["error"] = "combo error: %s: %s" % (type(exc).__name__, exc)
            self.error_count += 1
            try:
                self.runlog.write_row(row)
            except Exception:
                pass
            self.runlog.line("COMBO GAGAL res=%s b=%s sat=%d c=%d e=%d f=%d r=%d: %s"
                             % (self.resolution, self.brightness, sat, contrast, exposure, focus, rep, row["error"]))
            res = {"resolution": self.resolution,
                   "brightness": self.brightness,
                   "sat": sat, "contrast": contrast, "exposure": exposure,
                   "focus": focus, "repeat": rep,
                   "sharpness_roi": 0.0, "sharpness_frame": 0.0,
                   "sharpness_source": "", "gray": 0.0, "detected": False,
                   "bias": None, "lolos": 0, "n_holes": 0,
                   "error": row["error"], "resumed": False}
            self.results.append(res)
            return res

    # -- focus peak-find untuk satu exposure -------------------------------
    def focus_walk(self, sat, contrast, exposure, focus_center, rep=1):
        """Peak-find focus untuk satu nilai exposure (ulangan ke-rep).
        Kembalikan list hasil (satu per nilai focus yang diuji, termasuk
        titik tengah).

        Ketajaman yang dipakai untuk keputusan peak-find adalah
        sharpness_roi (varians Laplacian di ROI plat/lubang); sharpness
        seluruh frame hanya kolom sekunder di log.

        Mulai di focus_center, jalan NAIK selangkah demi selangkah selama
        ketajaman naik / datar; berhenti arah itu setelah 2 langkah
        berturut-turut dengan ketajaman < 80% dari terbaik arah itu.
        Lalu jalan TURUN dari tengah dengan aturan yang sama. Hard-stop di
        FOCUS_MIN / FOCUS_MAX.

        LANTAI KETAJAMAN (FOCUS_SHARPNESS_FLOOR, 5 Des 2026): aturan 80%
        di atas TIDAK CUKUP di foto gelap — sharpness_roi mendekati nol
        isinya noise, tidak pernah 2x drop berturut-turut, walk jadi full
        scan. Maka: (a) kalau ketajaman titik tengah saja sudah di bawah
        lantai, walk dilewati (cukup foto tengah — focus memang tidak
        bisa dicari di foto segelap itu); (b) kalau dalam satu arah
        ketajaman di bawah lantai 2 langkah berturut-turut, arah itu
        berhenti. (c) Cap FOCUS_MAX_STEPS_PER_DIR langkah per arah
        sebagai pengaman terakhir — walk tidak pernah jadi full scan.
        Aturan 80% yang lama tetap berlaku DI ATAS lantai."""
        results = []
        center = self.measure_combo(sat, contrast, exposure, focus_center, rep)
        results.append(center)
        center_sharp = center.get("sharpness_roi") or 0.0
        if center_sharp < FOCUS_SHARPNESS_FLOOR:
            # Tidak ada sinyal tepi yang bisa dicari di exposure ini
            # (foto terlalu gelap): jangan buang foto untuk focus walk.
            self.runlog.line(
                "FOCUS WALK DILEWATI res=%s b=%s e=%d: sharp tengah %.1f < lantai %.1f "
                "(foto terlalu gelap, focus tidak bisa dicari)"
                % (self.resolution, self.brightness, exposure, center_sharp, FOCUS_SHARPNESS_FLOOR))
            return results
        for direction in (+1, -1):
            best = center_sharp
            bad = 0
            below_floor = 0
            steps = 0
            f = focus_center
            while steps < FOCUS_MAX_STEPS_PER_DIR:
                f += direction * FOCUS_STEP
                if f < FOCUS_MIN or f > FOCUS_MAX:
                    break
                steps += 1
                res = self.measure_combo(sat, contrast, exposure, f, rep)
                results.append(res)
                sharp = res.get("sharpness_roi") or 0.0
                if sharp < FOCUS_SHARPNESS_FLOOR:
                    below_floor += 1
                    if below_floor >= 2:
                        # 2 langkah berturut-turut di bawah lantai: tidak
                        # ada sinyal tepi di arah ini, berhenti.
                        break
                else:
                    below_floor = 0
                if sharp > best:
                    best = sharp
                    bad = 0
                elif sharp >= 0.8 * best:
                    bad = 0  # datar / masih dekat terbaik: lanjut
                else:
                    bad += 1
                    if bad >= 2:
                        break
            else:
                # while habis karena cap langkah (bukan break): catat supaya
                # kelihatan di log kalau cap ini yang menghentikan walk.
                self.runlog.line(
                    "FOCUS WALK CAP res=%s b=%s e=%d arah=%+d: berhenti di %d langkah "
                    "(cap %d)" % (self.resolution, self.brightness, exposure, direction,
                                  steps, FOCUS_MAX_STEPS_PER_DIR))
        return results

    # -- apakah satu nilai exposure "jelek"? --------------------------------
    @staticmethod
    def exposure_is_bad(results):
        """Jelek bila: tidak ada satu pun foto terdeteksi, ATAU semua foto
        yang terdeteksi punya gray < BAD_EXPOSURE_GRAY (terlalu gelap).

        TANPA GT (aturan mengikat 5 Des 2026): bias/lolos TIDAK dipakai
        di sini — keduanya hanya penilaian setelah pengukuran selesai."""
        detected = [r for r in results if r.get("detected")]
        if not detected:
            return True
        if all((r.get("gray") or 0.0) < BAD_EXPOSURE_GRAY for r in detected):
            return True
        return False

    # -- sweep penuh ---------------------------------------------------------
    def run(self, exposure_start, focus_center, repeats=2, shuffle=False,
            shuffle_seed=20261205, resolutions=None, brightness_levels=None,
            sat_values=None, contrast_values=None, exposure_min=EXPOSURE_MIN):
        """Loop RESOLUSI (terluar) -> BRIGHTNESS (PWM lampu) -> ulangan ->
        sat x contrast -> exposure -> focus. Untuk tiap resolusi, kamera
        di-set lebar/tingginya sekali (set_resolution + verifikasi) lalu
        sweep penuh jalan di dalamnya; resolusi yang kameranya menolak
        ukuran itu dilewati, sweep lanjut ke resolusi berikutnya. Untuk
        tiap level brightness, lampu di-set lewat Arduino sekali
        (set_brightness + tunggu settle) lalu sweep jalan di level itu;
        bila Arduino GAGAL di tengah jalan, sweep BERHENTI bersih
        (jangan sweep dengan lampu nyangkut di level yang salah).

        Aturan berhenti exposure berlaku PER kombinasi (sat, contrast):
        2 exposure jelek berturut-turut hanya mengakhiri loop exposure
        kombinasi itu; sweep lanjut ke kombinasi berikutnya. StopSweep
        ditangkap di dalam loop per-kombinasi, jadi tidak pernah
        menghentikan seluruh sweep. Cap foto tetap menghentikan semuanya.

        --shuffle mengacak urutan kombinasi (sat, contrast) dengan seed
        tetap (default 20261205, bisa diubah --shuffle-seed); urutan
        exposure di dalam satu kombinasi tetap turun -1..-9 karena
        aturan berhenti adaptif bergantung pada urutan itu."""
        if resolutions is None:
            resolutions = list(RESOLUTIONS)
        if brightness_levels is None:
            brightness_levels = list(PWM_LEVELS)
        if sat_values is None:
            sat_values = list(SAT_VALUES)
        if contrast_values is None:
            contrast_values = list(CONTRAST_VALUES)
        combos = [(sat, contrast)
                  for sat in sat_values for contrast in contrast_values]
        if shuffle:
            random.Random(shuffle_seed).shuffle(combos)
            self.runlog.line("Urutan kombinasi (sat, contrast) diacak "
                             "(--shuffle, seed=%d): %s"
                             % (shuffle_seed, combos))
        try:
            for width, height, res_tag in resolutions:
                if not self.set_resolution(width, height, res_tag):
                    # Kamera menolak ukuran ini — lewati resolusi ini.
                    print("Resolusi %s (%dx%d) DILEWATI: kamera tidak mau "
                          "jalan di ukuran itu." % (res_tag, width, height))
                    continue
                print("=== RESOLUSI %s (%dx%d) ===" % (res_tag, width, height))
                for pwm in brightness_levels:
                    # Set lampu SEKALI per level PWM (bukan per foto).
                    try:
                        self.set_brightness(pwm)
                    except ArduinoError as exc:
                        # Lampu tidak bisa di-set — berhenti, jangan sweep
                        # buta dengan lampu nyangkut di level sebelumnya.
                        msg = ("berhenti: Arduino gagal set PWM %s: %s"
                               % (pwm, exc))
                        print("ARDUINO GAGAL: %s" % exc)
                        self.runlog.line("ARDUINO GAGAL set PWM %s: %s — "
                                         "sweep berhenti." % (pwm, exc))
                        return msg
                    print("--- BRIGHTNESS PWM %s ---"
                          % ("(lampu 24V penuh, tanpa Arduino)"
                             if pwm is None else pwm))
                    for rep in range(1, repeats + 1):
                        for sat, contrast in combos:
                            bad_streak = 0
                            try:
                                for exposure in range(exposure_start, exposure_min - 1, -1):
                                    try:
                                        results = self.focus_walk(sat, contrast, exposure,
                                                                  focus_center, rep)
                                    except CapReached:
                                        raise
                                    except Exception as exc:
                                        self.runlog.line(
                                            "EXPOSURE GAGAL res=%s b=%s sat=%d c=%d e=%d r=%d: %s: %s"
                                            % (res_tag, self.brightness, sat, contrast, exposure, rep,
                                               type(exc).__name__, exc))
                                        results = []
                                    if self.exposure_is_bad(results):
                                        bad_streak += 1
                                        self.runlog.line(
                                            "exposure e=%d JELEK (berturut-turut %d/2) "
                                            "res=%s b=%s sat=%d c=%d r=%d"
                                            % (exposure, bad_streak, res_tag, self.brightness, sat, contrast, rep))
                                        if bad_streak >= 2:
                                            raise StopSweep(
                                                "2 exposure jelek berturut-turut (res=%s b=%s sat=%d c=%d "
                                                "r=%d, terakhir e=%d)"
                                                % (res_tag, self.brightness, sat, contrast, rep, exposure))
                                    else:
                                        bad_streak = 0
                            except CapReached:
                                raise
                            except StopSweep as exc:
                                # Hanya loop exposure kombinasi ini yang berhenti;
                                # sweep lanjut ke kombinasi (sat, contrast) berikut.
                                self.runlog.line("STOP exposure combo ini: %s" % exc)
                                continue
        except CapReached:
            self.runlog.line("STOP: cap --max-photos tercapai (%d foto)"
                             % self.max_photos)
            return "cap max-photos (%d)" % self.max_photos
        return "selesai (semua kombinasi)"


# ===========================================================================
# SUMMARY + DRY-RUN + MAIN
# ===========================================================================
def write_summary(log_dir, photo_dir, log_root_note, photo_root_note,
                  photos_taken, elapsed_s, stop_reason, error_count, results,
                  resolutions=None):
    """summary.txt di log dir — selalu ditulis, termasuk saat Ctrl+C."""
    lines = []
    lines.append("SWEEP CAPTURE — RINGKASAN")
    lines.append("waktu selesai: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    if resolutions:
        lines.append("resolusi: %s" % ", ".join(
            "%s (%dx%d)" % (t, w, h) for w, h, t in resolutions))
    lines.append("root foto: %s (%s)" % (photo_dir, photo_root_note))
    lines.append("root log: %s (%s)" % (log_dir, log_root_note))
    lines.append("total foto diambil (run ini): %d" % photos_taken)
    lines.append("total hasil tercatat (termasuk resume): %d" % len(results))
    lines.append("waktu jalan: %.1f detik (%.1f menit)" % (elapsed_s, elapsed_s / 60.0))
    lines.append("alasan berhenti: %s" % stop_reason)
    lines.append("jumlah error: %d" % error_count)
    detected = [r for r in results if r.get("detected") and r.get("bias") is not None]
    if detected:
        best = max(detected, key=lambda r: (r["lolos"], -abs(r["bias"])))
        lines.append("setting terbaik: lolos=%d/11 bias=%+.4f mm gray=%.1f sharp_roi=%.1f "
                     "res=%s brightness=%s sat=%s contrast=%s exposure=%s focus=%s%s"
                     % (best["lolos"], best["bias"], best.get("gray", 0.0),
                        best.get("sharpness_roi", 0.0),
                        best.get("resolution", "?"),
                        best.get("brightness", "?"),
                        best.get("sat", "?"), best.get("contrast", "?"),
                        best.get("exposure", "?"), best.get("focus", "?"),
                        (" foto=" + best["photo_file"]) if best.get("photo_file") else ""))
    else:
        lines.append("setting terbaik: TIDAK ADA foto yang terdeteksi")
    text = "\n".join(lines) + "\n"
    try:
        with open(os.path.join(log_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass
    return text


def parse_brightness_levels(value):
    """Ubah --brightness-levels (misal "64,128,255") jadi daftar int 0-255.
    None / string kosong -> PWM_LEVELS default (mode all-in).
    Nilai di luar 0-255 / bukan angka -> ValueError."""
    if value is None or not str(value).strip():
        return list(PWM_LEVELS)
    out = []
    for raw in str(value).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            v = int(raw)
        except ValueError:
            raise ValueError("brightness bukan angka: %r (pakai 0-255, "
                             "dipisah koma, misal --brightness-levels 64,128,255)"
                             % raw)
        if not 0 <= v <= 255:
            raise ValueError("brightness di luar 0-255: %d" % v)
        if v not in out:
            out.append(v)
    if not out:
        return list(PWM_LEVELS)
    return out


def parse_int_list(value, name, lo, hi, default):
    """Ubah --saturation / --contrast (misal "0,255") jadi daftar int.
    None / kosong -> default. Nilai di luar lo-hi / bukan angka ->
    ValueError."""
    if value is None or not str(value).strip():
        return list(default)
    out = []
    for raw in str(value).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            v = int(raw)
        except ValueError:
            raise ValueError("%s bukan angka: %r" % (name, raw))
        if not lo <= v <= hi:
            raise ValueError("%s di luar %d-%d: %d" % (name, lo, hi, v))
        if v not in out:
            out.append(v)
    if not out:
        return list(default)
    return out


def print_dry_run(max_photos, exposure_start, focus_center, repeats=2,
                  shuffle=False, shuffle_seed=20261205, resolutions=None,
                  log_csv_path=None, brightness_levels=None, sat_values=None,
                  contrast_values=None, arduino_port=None, no_arduino=False,
                  exposure_min=EXPOSURE_MIN):
    """Rencana sweep TANPA menyentuh kamera (dan tanpa membuat folder).
    Bila log_csv_path diberikan dan filenya ada, laporkan berapa setting
    yang akan di-skip karena sudah ada di log itu (resume) — log lama
    tanpa kolom resolution dihitung sebagai 4K, log lama tanpa kolom
    brightness dihitung sebagai lampu 24V penuh (bukan PWM)."""
    if resolutions is None:
        resolutions = list(RESOLUTIONS)
    if brightness_levels is None:
        brightness_levels = list(PWM_LEVELS)
    if sat_values is None:
        sat_values = list(SAT_VALUES)
    if contrast_values is None:
        contrast_values = list(CONTRAST_VALUES)
    print("DRY-RUN — rencana sweep (kamera TIDAK disentuh, tidak ada foto)")
    print("  resolusi              : %s"
          % ", ".join("%s (%dx%d)" % (t, w, h) for w, h, t in resolutions))
    print("                          (loop terluar: tiap resolusi di-set sekali,")
    print("                          lalu sweep penuh jalan di dalamnya; nama file")
    print("                          {n}_{RES}_f{focus}_c{contrast}_s{sat}_e{exposure}_b{pwm}_r{rep}.png;")
    print("                          mm/px di-scale dari lebar: 4K 0.11592, 2K 0.17388,")
    print("                          1080 0.23184, 720 0.34776)")
    if no_arduino:
        print("  brightness            : TIDAK DIKONTROL (--no-arduino) — lampu 24V penuh,")
        print("                          nama file tanpa tag _b, kolom brightness kosong")
        n_pwm = 1
    else:
        print("  brightness (PWM)      : %s (%d level, Arduino %s, baud 9600)"
              % (brightness_levels, len(brightness_levels), arduino_port))
        print("                          (lampu di-set per level, tunggu %.1f dtk sampai stabil)"
              % ARDUINO_SETTLE_SECONDS)
        n_pwm = len(brightness_levels)
    print("  saturation x contrast : %s x %s = %d kombinasi"
          % (sat_values, contrast_values, len(sat_values) * len(contrast_values)))
    print("  urutan kombinasi      : %s"
          % ("acak (--shuffle, seed=%d)" % shuffle_seed if shuffle
             else "tetap (sat naik, lalu contrast naik)"))
    print("  ulangan per setting   : %d (--repeats)" % repeats)
    print("  exposure              : %d turun sampai %d (batas luar, %d nilai)"
          % (exposure_start, exposure_min, exposure_start - exposure_min + 1))
    print("  focus                 : peak-find adaptif dari tengah %d, langkah %d,"
          % (focus_center, FOCUS_STEP))
    print("                          jalan naik lalu turun; berhenti tiap arah setelah")
    print("                          2 langkah berturut-turut < 80% ketajaman terbaik")
    print("                          arah itu; hard-stop %d..%d; lantai ketajaman %.1f"
          % (FOCUS_MIN, FOCUS_MAX, FOCUS_SHARPNESS_FLOOR))
    print("                          (di bawah lantai: walk dilewati / arah berhenti);")
    print("                          cap %d langkah per arah (anti full-scan)"
          % FOCUS_MAX_STEPS_PER_DIR)
    print("  ketajaman focus       : sharpness_roi (varians Laplacian di ROI")
    print("                          plat/lubang, metrik utama); sharpness_frame")
    print("                          (seluruh frame) hanya kolom sekunder")
    print("  urutan                : resolusi -> brightness -> ulangan -> sat -> contrast -> exposure -> focus")
    print("                          (1 exposure = test focus + delta-nya)")
    print("  berhenti exposure     : 2 nilai exposure jelek berturut-turut")
    print("                          (deteksi gagal / gray < %.1f) — TANPA GT, dan"
          % BAD_EXPOSURE_GRAY)
    print("                          hanya mengakhiri loop exposure kombinasi itu,")
    print("                          sweep lanjut ke kombinasi berikutnya")
    print("  cap foto              : %d (berhenti bersih bila tercapai)" % max_photos)
    # Batas atas kasar: semua exposure x seluruh rentang focus.
    worst_focus = (FOCUS_MAX - focus_center) // FOCUS_STEP + \
        (focus_center - FOCUS_MIN) // FOCUS_STEP + 1
    worst = len(resolutions) * n_pwm * len(sat_values) * len(contrast_values) * repeats * \
        (exposure_start - exposure_min + 1) * worst_focus
    print("  batas atas kasar      : %d foto (bila focus jalan penuh tiap exposure;"
          % worst)
    print("                          kenyataannya jauh lebih sedikit karena peak-find")
    print("                          berhenti dini + aturan 2-exposure-jelek)")
    # Perkiraan realistis: peak-find biasanya menguji ~7 nilai focus per
    # exposure (tengah + beberapa langkah tiap arah), bukan 501.
    realistis = len(resolutions) * n_pwm * len(sat_values) * len(contrast_values) * repeats * \
        (exposure_start - exposure_min + 1) * 7
    print("  perkiraan realistis   : ~%d foto (peak-find ~7 focus per exposure; "
          "aturan 2-exposure-jelek memotong ujung gelap/terang)" % realistis)
    # Resume: berapa setting yang sudah ada di log dan akan di-skip.
    if log_csv_path:
        print("  log resume dibaca dari: %s" % log_csv_path)
        if os.path.exists(log_csv_path):
            logged = load_logged(log_csv_path)
            per_res = {}
            per_bri = {}
            for key in logged:
                per_res[key[0]] = per_res.get(key[0], 0) + 1
                per_bri[key[1]] = per_bri.get(key[1], 0) + 1
            print("  resume-skip         : %d setting sudah ada di log, akan dilewati "
                  "(tidak difoto ulang)" % len(logged))
            for _w, _h, tag in resolutions:
                print("                          %s: %d setting sudah ada"
                      % (tag, per_res.get(tag, 0)))
            for bri in brightness_levels:
                print("                          PWM %s: %d setting sudah ada"
                      % (bri, per_bri.get(bri, 0)))
            if per_bri.get(None):
                print("                          tanpa PWM (log v1 / tanpa Arduino): %d setting"
                      % per_bri[None])
            if per_res.get("4K"):
                try:
                    with open(log_csv_path, encoding="utf-8") as _f:
                        _has_res_col = "resolution" in (_f.readline() or "")
                except OSError:
                    _has_res_col = True
                if not _has_res_col:
                    print("                          (log lama tanpa kolom resolution — "
                          "barisnya dihitung sebagai 4K)")
        else:
            print("  resume-skip         : 0 — file log itu belum ada (run baru, "
                  "tidak ada yang di-skip).")
            print("                          Untuk MELANJUTKAN run lama, jalankan dengan")
            print("                          --log-dir yang sama dengan run lama itu")
            print("                          (misal --log-dir D:/logs/time_0148).")
    print("  catatan               : angka focus 450 HANYA titik awal, bukan patokan")
    print("                          range — range ketemu dari sweep.")


def parse_args(argv=None):
    # MODE ALL-IN: semua argumen opsional dan punya nilai default dari
    # konstanta di atas script, jadi `python sweep_capture.py` tanpa
    # argumen langsung menjalankan sweep FULL. Argumen CLI di bawah ini
    # HANYA override nilai default — tidak ada satu pun argumen wajib.
    ap = argparse.ArgumentParser(
        description="MODE ALL-IN (default): jalankan TANPA argumen untuk sweep "
                    "FULL dengan semua nilai default — tidak perlu setting "
                    "satu-satu dulu. Adaptive camera-parameter sweep "
                    "(brightness PWM lampu via Arduino + exposure/focus/"
                    "saturation/contrast) + fast measurement "
                    "untuk rig plat 11 lubang 10L. Foto + log ke D: bila bisa "
                    "ditulis, kalau tidak ke fallback C:.",
        epilog="MODE ALL-IN — tanpa argumen, yang dijalankan adalah: "
               "(1) KEEMPAT resolusi 4K (3840x2160), 2K (2560x1440), 1080 "
               "(1920x1080), 720 (1280x720) — loop terluar, tiap resolusi "
               "di-set sekali lalu sweep penuh jalan di dalamnya; nama file "
               "{n}_{RES}_f{focus}_c{contrast}_s{sat}_e{exposure}_b{pwm}_r{rep}.png "
               "(file lama tanpa tag _b = lampu 24V penuh tanpa PWM; file lama "
               "tanpa tag = 4K); mm/px di-scale dari lebar frame; "
               "(2) 8 level brightness PWM [16, 32, 64, 96, 128, 160, 192, 255] "
               "lewat Arduino COM6 (baud 9600, tunggu 0,5 dtk per level) — "
               "loop kedua setelah resolusi; bila port Arduino tidak bisa "
               "dibuka, sweep BERHENTI dengan pesan jelas (jangan sweep "
               "dengan lampu nyangkut); --no-arduino melewati kontrol lampu; "
               "(3) saturation [0] x contrast [33] (dikunci — EDA v1 "
               "membuktikan tidak berpengaruh; override darurat "
               "--saturation / --contrast); "
               "(4) semua exposure -1 turun sampai -9, berhenti adaptif "
               "PER KOMBINASI setelah 2 exposure jelek berturut-turut "
               "(deteksi gagal / gray < 10 — TANPA GT, tidak menghentikan "
               "seluruh sweep); "
               "(5) focus peak-find adaptif per exposure, mulai dari tengah "
               "450, langkah 2, jalan naik lalu turun, berhenti tiap arah "
               "setelah 2 langkah berturut-turut < 80% ketajaman terbaik "
               "(ketajaman = sharpness_roi, varians Laplacian di ROI "
               "plat/lubang), dengan lantai ketajaman 3,0 (di bawah lantai: "
               "walk dilewati / arah berhenti) dan cap 25 langkah per arah; "
               "(6) setiap setting difoto 2 kali (--repeats 2, ulangan "
               "ditandai _r1/_r2 di nama file dan kolom repeat di log); "
               "(7) fast measure MIC RAW per foto (11 lubang, identitas dari "
               "posisi saja, GT VMS hanya untuk penilaian bias/lolos); "
               "(8) output foto ke D:/captures dan log ke D:/logs/time_HHMM/ "
               "(fallback C:/Users/NPC/Documents/skripsi/captures/new_test "
               "bila D: tidak bisa ditulis), resume-safe (kunci resume "
               "mencakup resolusi DAN brightness), log CSV "
               "incremental per foto. "
               "RESUME: log dir baru dibuat per run, jadi untuk MELANJUTKAN "
               "run lama pakai --log-dir YANG SAMA dengan run lama itu; "
               "setting yang sudah ada di log (log lama tanpa kolom "
               "resolution dihitung sebagai 4K, tanpa kolom brightness "
               "dihitung sebagai lampu 24V penuh) di-skip, tidak difoto ulang. "
               "--dry-run melaporkan berapa setting yang akan di-skip dan "
               "dari log mana. "
               "Argumen CLI di bawah HANYA override nilai default itu. "
               "Contoh: python sweep_capture.py | "
               "python sweep_capture.py --dry-run | "
               "python sweep_capture.py --dry-run --resolutions 2K | "
               "python sweep_capture.py --resolutions 2K,720 | "
               "python sweep_capture.py --brightness-levels 64,128,255 | "
               "python sweep_capture.py --no-arduino --dry-run | "
               "python sweep_capture.py --log-dir D:/logs/time_0148 | "
               "python sweep_capture.py --max-photos 500")
    ap.add_argument("--photo-dir", default=None,
                    help="paksa direktori foto (default: D:/captures, fallback C:)")
    ap.add_argument("--log-dir", default=None,
                    help="paksa direktori log (default: D:/logs/time_HHMM, fallback C:)")
    ap.add_argument("--max-photos", type=int, default=10000,
                    help="cap jumlah foto, berhenti bersih bila tercapai (default 10000; "
                         "perkiraan realistis sweep v2 penuh ~4000-6500 foto, jadi cap "
                         "ini di atas perkiraan tapi tetap jadi pengaman bila focus "
                         "walk lepas kendali)")
    ap.add_argument("--dry-run", action="store_true",
                    help="tampilkan rencana sweep saja, tanpa menyentuh kamera")
    ap.add_argument("--exposure-start", type=int, default=EXPOSURE_START,
                    help="exposure awal (default -1, turun sampai --exposure-min)")
    ap.add_argument("--exposure-min", type=int, default=EXPOSURE_MIN,
                    help="exposure paling gelap yang dicoba (default -9); "
                         "misal --exposure-min -6 untuk memotong -7/-8/-9 "
                         "yang sudah ketahuan jelek")
    ap.add_argument("--resolutions", default=None, metavar="TAG[,TAG...]",
                    help="resolusi yang dijalankan, dipisah koma, misal "
                         "--resolutions 2K atau --resolutions 2K,720,1080 "
                         "(case-insensitive; yang dikenal: 4K, 2K, 1080, 720; "
                         "tanpa argumen = semua empat resolusi, mode all-in)")
    ap.add_argument("--focus-center", type=int, default=FOCUS_CENTER,
                    help="titik awal peak-find focus (default 450, hanya titik awal)")
    ap.add_argument("--repeats", type=int, default=2,
                    help="berapa kali setiap setting difoto (default 2); ulangan "
                         "ke-r ditandai _r{r} di nama file dan kolom repeat di log")
    ap.add_argument("--shuffle", action="store_true",
                    help="acak urutan kombinasi (saturation, contrast) dengan seed "
                         "tetap (default 20261205, lihat --shuffle-seed); urutan "
                         "exposure di dalam satu kombinasi tetap turun -1..-9 "
                         "karena aturan berhenti adaptif bergantung pada urutan itu")
    ap.add_argument("--shuffle-seed", type=int, default=20261205,
                    help="seed pengacakan --shuffle (default 20261205; seed yang "
                         "sama = urutan yang sama, jadi sweep bisa diulang persis)")
    ap.add_argument("--brightness-levels", default=None, metavar="PWM[,PWM...]",
                    help="level PWM lampu (0-255, dipisah koma), misal "
                         "--brightness-levels 64,128,255 (default: "
                         "16,32,64,96,128,160,192,255; lampu di-set per level "
                         "lewat Arduino, tunggu 0,5 dtk sampai stabil)")
    ap.add_argument("--arduino-port", default=ARDUINO_PORT,
                    help="port serial Arduino (default COM6; cek di Device Manager)")
    ap.add_argument("--arduino-baud", type=int, default=ARDUINO_BAUD,
                    help="baud serial Arduino (default 9600 — HARUS sama dengan "
                         "Serial.begin() di sketch Arduino)")
    ap.add_argument("--no-arduino", action="store_true",
                    help="lewati kontrol lampu (lampu 24V penuh, nama file tanpa "
                         "tag _b, kolom brightness kosong); hanya untuk testing "
                         "tanpa Arduino. Tanpa flag ini, port Arduino yang gagal "
                         "dibuka MENGHENTIKAN sweep (bukan sweep buta).")
    ap.add_argument("--saturation", default=None, metavar="S[,S...]",
                    help="nilai saturation, dipisah koma (default: 0 saja — "
                         "dikunci, EDA v1 membuktikan tidak berpengaruh; "
                         "override darurat, misal --saturation 0,255)")
    ap.add_argument("--contrast", default=None, metavar="C[,C...]",
                    help="nilai contrast, dipisah koma (default: 33 saja — "
                         "dikunci, EDA v1 membuktikan tidak berpengaruh; "
                         "override darurat, misal --contrast 33,255)")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    args = ap.parse_args(argv)
    try:
        args.resolutions = parse_resolutions(args.resolutions)
    except ValueError as exc:
        ap.error(str(exc))
    try:
        args.brightness_levels = parse_brightness_levels(args.brightness_levels)
    except ValueError as exc:
        ap.error(str(exc))
    try:
        args.sat_values = parse_int_list(args.saturation, "saturation", 0, 255, SAT_VALUES)
        args.contrast_values = parse_int_list(args.contrast, "contrast", 0, 255, CONTRAST_VALUES)
    except ValueError as exc:
        ap.error(str(exc))
    if args.no_arduino:
        args.brightness_levels = [None]
    return args


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    stamp_hhmm = datetime.now().strftime("%H%M")
    def _alarm(title, msg):
        if args.alarm and send_alarm is not None:
            send_alarm(title, msg)
    if args.dry_run:
        # Path log yang AKAN dibaca untuk resume — dihitung saja, tanpa
        # membuat folder dan tanpa menyentuh kamera. Bila --log-dir tidak
        # diberikan, yang dibaca adalah log dir default jam ini (biasanya
        # belum ada -> 0 skip; untuk melanjutkan run lama, beri --log-dir
        # yang sama dengan run lama itu, lalu dry-run melaporkan
        # jumlah skip-nya).
        if args.log_dir:
            dry_log_csv = os.path.join(args.log_dir, "sweep_log.csv")
        else:
            dry_log_csv = os.path.join(LOG_DIR_D, "time_%s" % stamp_hhmm,
                                       "sweep_log.csv")
        print_dry_run(args.max_photos, args.exposure_start, args.focus_center,
                      args.repeats, args.shuffle, args.shuffle_seed,
                      args.resolutions, dry_log_csv, args.brightness_levels,
                      args.sat_values, args.contrast_values,
                      args.arduino_port, args.no_arduino, args.exposure_min)
        _alarm("Dry-run selesai", "Rencana sweep ditampilkan, kamera tidak disentuh.")
        return 0

    # -- root foto & log (D: dulu, fallback C: bila D: tidak bisa ditulis) --
    if args.photo_dir:
        try:
            os.makedirs(args.photo_dir, exist_ok=True)
        except OSError as exc:
            print("ERROR: tidak bisa membuat --photo-dir %s: %s" % (args.photo_dir, exc))
            _alarm("Sweep dibatalkan", "Tidak bisa membuat --photo-dir.")
            return 1
        photo_dir, photo_note = args.photo_dir, "dipaksa --photo-dir"
    else:
        photo_dir, photo_note = resolve_root(CAPTURE_DIR_D, FALLBACK_PHOTO_DIR)
        photo_note = "D:" if photo_note == "default" else "fallback C: (D: tidak bisa ditulis)"
    if args.log_dir:
        try:
            os.makedirs(args.log_dir, exist_ok=True)
        except OSError as exc:
            print("ERROR: tidak bisa membuat --log-dir %s: %s" % (args.log_dir, exc))
            _alarm("Sweep dibatalkan", "Tidak bisa membuat --log-dir.")
            return 1
        log_dir, log_note = args.log_dir, "dipaksa --log-dir"
    else:
        log_base_default = os.path.join(LOG_DIR_D, "time_%s" % stamp_hhmm)
        log_base_fallback = os.path.join(FALLBACK_LOG_DIR, "time_%s" % stamp_hhmm)
        log_dir, log_note = resolve_root(log_base_default, log_base_fallback)
        log_note = "D:" if log_note == "default" else "fallback C: (D: tidak bisa ditulis)"

    try:
        os.makedirs(photo_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
    except OSError as exc:
        print("ERROR: tidak bisa membuat folder foto/log: %s" % exc)
        _alarm("Sweep dibatalkan", "Tidak bisa membuat folder foto/log.")
        return 1

    runlog = RunLog(log_dir)
    runlog.line("START sweep_capture.py foto=%s (%s) log=%s (%s) max_photos=%d "
                "exposure_start=%d focus_center=%d repeats=%d shuffle=%s "
                "shuffle_seed=%d resolutions=%s brightness_levels=%s arduino=%s%s"
                % (photo_dir, photo_note, log_dir, log_note, args.max_photos,
                   args.exposure_start, args.focus_center, args.repeats,
                   args.shuffle, args.shuffle_seed,
                   ",".join(t for _w, _h, t in args.resolutions),
                   ",".join(str(b) for b in args.brightness_levels),
                   ("TIDAK DIKONTROL (--no-arduino)" if args.no_arduino
                    else "%s baud %d" % (args.arduino_port, args.arduino_baud)),
                   " sat=%s contrast=%s" % (args.sat_values, args.contrast_values)))

    # -- mode ALL-IN: tanpa override apa pun = sweep FULL dengan default --
    all_in = (args.photo_dir is None and args.log_dir is None
              and args.max_photos == 10000  # default --max-photos
              and args.exposure_start == EXPOSURE_START
              and args.focus_center == FOCUS_CENTER
              and args.repeats == 2 and not args.shuffle
              and args.shuffle_seed == 20261205
              and args.resolutions == list(RESOLUTIONS)
              and args.brightness_levels == list(PWM_LEVELS)
              and args.sat_values == list(SAT_VALUES)
              and args.contrast_values == list(CONTRAST_VALUES)
              and not args.no_arduino
              and args.arduino_port == ARDUINO_PORT
              and args.arduino_baud == ARDUINO_BAUD)
    if all_in:
        print("MODE ALL-IN: sweep FULL dengan nilai default "
              "(resolusi 4K + 2K + 1080 + 720, brightness PWM "
              "[16, 32, 64, 96, 128, 160, 192, 255] via Arduino COM6, "
              "sat [0] x contrast [33], exposure -1..-9, "
              "focus peak-find dari 450, 2 ulangan per setting) — tanpa argumen.")
        runlog.line("MODE ALL-IN (tanpa argumen): sweep FULL dengan default.")

    # -- Arduino (buka DULU, sebelum kamera): port gagal = berhenti,
    #    jangan sweep dengan lampu nyangkut di satu brightness. --
    arduino = None
    if not args.no_arduino:
        arduino = ArduinoLamp(args.arduino_port, args.arduino_baud)
        try:
            arduino.open()
        except ArduinoError as exc:
            print("ARDUINO GAGAL: %s" % exc)
            print("Sweep dibatalkan (lampu tidak bisa dikontrol — jangan "
                  "sweep buta). Perbaiki port/kabel lalu jalankan lagi, "
                  "atau pakai --no-arduino untuk testing tanpa kontrol lampu.")
            runlog.line("ARDUINO GAGAL: %s — sweep dibatalkan." % exc)
            runlog.close()
            _alarm("Sweep dibatalkan", "Arduino gagal dibuka, sweep dibatalkan.")
            return 1
        print("Arduino OK: %s baud %d (PWM 0-255, settle %.1f dtk/level)"
              % (args.arduino_port, args.arduino_baud, ARDUINO_SETTLE_SECONDS))
        runlog.line("Arduino OK: %s baud %d." % (args.arduino_port, args.arduino_baud))
    else:
        print("Arduino DILEWATI (--no-arduino): lampu 24V penuh, brightness "
              "tidak dikontrol.")
        runlog.line("Arduino dilewati (--no-arduino).")

    # -- kamera (tidak ada kamera = keluar tenang, tanpa traceback) --
    # Resolusi TIDAK dicek di sini: tiap resolusi di-set + diverifikasi
    # sendiri oleh Sweeper.set_resolution di awal loop resolusinya, dan
    # resolusi yang ditolak kamera dilewati (bukan abort seluruh sweep).
    try:
        cam = open_camera()
    except Exception as exc:
        print("Kamera tidak bisa dibuka: %s: %s" % (type(exc).__name__, exc))
        runlog.line("Kamera tidak bisa dibuka: %s" % exc)
        runlog.close()
        _alarm("Sweep dibatalkan", "Kamera tidak bisa dibuka.")
        return 0
    if cam is None:
        print("Kamera tidak ditemukan / tidak bisa dibuka — sweep dibatalkan "
              "(tidak ada foto yang diambil).")
        runlog.line("Kamera tidak ditemukan / tidak bisa dibuka — sweep dibatalkan.")
        runlog.close()
        _alarm("Sweep dibatalkan", "Kamera tidak ditemukan.")
        return 0
    print("Kamera OK | resolusi: %s | foto: %s (%s) | log: %s (%s)"
          % (", ".join(t for _w, _h, t in args.resolutions),
             photo_dir, photo_note, log_dir, log_note))

    logged = load_logged(runlog.csv_path)
    if logged:
        print("Resume: %d kombinasi sudah ada di log, dilewati (tidak difoto ulang)."
              % len(logged))
        runlog.line("Resume: %d kombinasi sudah ada di log, dilewati." % len(logged))

    sweeper = Sweeper(cam, photo_dir, runlog, logged, args.max_photos, arduino)
    stop_reason = "selesai (semua kombinasi)"
    try:
        stop_reason = sweeper.run(args.exposure_start, args.focus_center,
                                  args.repeats, args.shuffle, args.shuffle_seed,
                                  args.resolutions, args.brightness_levels,
                                  args.sat_values, args.contrast_values,
                                  args.exposure_min)
    except KeyboardInterrupt:
        stop_reason = "dihentikan pengguna (Ctrl+C)"
        print("\nDihentikan pengguna (Ctrl+C) — menulis ringkasan...")
        runlog.line("Dihentikan pengguna (Ctrl+C).")
    except Exception as exc:
        # Satu error tak terduga di luar sweep loop: catat, tetap tulis summary.
        stop_reason = "error tak terduga: %s: %s" % (type(exc).__name__, exc)
        runlog.line("ERROR tak terduga di sweep: %s" % stop_reason)
    finally:
        try:
            cam.release()
        except Exception:
            pass
        try:
            if arduino is not None:
                arduino.close()
        except Exception:
            pass
        elapsed = time.time() - t0
        # Lengkapi info setting di hasil resume untuk summary terbaik.
        summary_text = write_summary(
            log_dir, photo_dir, log_note, photo_note, sweeper.photos_taken,
            elapsed, stop_reason, sweeper.error_count, sweeper.results,
            args.resolutions)
        runlog.line("SELESAI: %s | foto diambil: %d | error: %d | %.1f detik"
                    % (stop_reason, sweeper.photos_taken, sweeper.error_count, elapsed))
        runlog.close()
    print(summary_text)
    print("Ringkasan tersimpan di: %s" % os.path.join(log_dir, "summary.txt"))
    _alarm("Sweep selesai",
           "Foto diambil: %d | error: %d | %s"
           % (sweeper.photos_taken, sweeper.error_count, stop_reason))
    return 0


if __name__ == "__main__":
    sys.exit(main())
