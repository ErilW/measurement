#!/usr/bin/env python3
"""Kalibrasi mm/px dari foto papan catur (standalone, satu file).

Metode SAMA seperti tes terang 10L (tes_terang_10l/calib.py::board_mmpp):
cv2.findChessboardCornersSB pola (6,4), kotak 35.0 mm, mm/px per kotak
= 35 / panjang sisi rata-rata; median per foto.

Cara pakai yang DIANJURKAN: 2 foto — satu kertas horizontal (hor), satu
vertikal (ver), kertas diputar 90 derajat di antara keduanya. Median dari
keduanya meratakan bias arah x vs y dan mengurangi noise deteksi sudut.
Satu foto tetap boleh, tapi 2 lebih bagus.

PENTING — dua hal yang menentukan ketepatan mm/px:
  1. KETAJAMAN (focus). Sudut papan catur dideteksi dari gradien; foto blur
     bikin sudut tidak presisi dan mm/px meleset. Setiap foto di sini
     dilaporkan ketajamannya (sharpness = variansi Laplacian; makin besar
     makin tajam). Foto kalibrasi 10L yang bagus: sharpness ~50-70 (4K,
     full frame). Kalau jauh di bawah itu, fotonya blur — ulangi dengan
     focus yang benar (pakai tombol A / autofocus di calib_per_res.py).
  2. BIDANG (tinggi). Kertas catur HARUS ditaruh DI ATAS plat (bidang yang
     sama dengan permukaan atas plat, tempat lubang diukur), BUKAN di meja
     di samping plat. Selisih tinggi 2 mm (tebal plat) = error skala
     2/280 = 0,7% di 4L (~0,10 mm pada lubang 14 mm) dan 2/400 = 0,5%
     di 10L. Kertas di atas plat hanya ~0,1 mm di atas permukaan plat,
     jadi boleh diabaikan.
  3. CAHAYA. mm/px (geometri) seharusnya tidak tergantung cahaya, TAPI
     deteksi sudut bisa bergeser kalau cahaya berubah (kontras tepi ikut
     berubah). Uji: foto papan catur yang sama di beberapa level cahaya
     (PWM/exposure beda, focus + tinggi SAMA), lalu bandingkan mm/px dan
     gray-mean di bawah. Kalau mm/px stabil -> kalibrasi aman di semua
     cahaya. Kalau berubah -> kalibrasi harus di cahaya yang sama dengan
     waktu pengukuran.

Contoh:
  python calib.py hor.png ver.png
  python calib.py foto_calib.png
  python calib.py --folder D:/calib_4l
  python calib.py a.png b.png c.png --square-mm 35.0 --pattern 6,4

Nilai akhir (median) dipakai ke script ukur, misal:
  python ukur_satu_with_model.py --input foto.png --mm-px 0.08162

Hanya butuh cv2 + numpy + argparse. Tidak pakai GT lubang apa pun:
kalibrasi ini hanya pakai papan catur 35 mm, bukan GT.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

DEFAULT_SQUARE_MM = 35.0
DEFAULT_PATTERN = (6, 4)  # (kolom, baris) sudut papan catur


def sharpness(gray):
    """Ketajaman foto: variansi Laplacian (makin besar makin tajam).

    Diukur pada frame full-res. Foto kalibrasi 10L yang bagus: ~50-70
    (4K). Blur berat: <20. Nilai ini tergantung resolusi dan isi frame,
    jadi yang penting adalah PERBANDINGAN antar foto yang sama (focus /
    cahaya beda), bukan angka absolutnya. Untuk perbandingan focus, yang
    dicari adalah nilai TERTINGGI.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def board_mmpp(path, square_mm=DEFAULT_SQUARE_MM,
               pattern=DEFAULT_PATTERN):
    """Satu foto papan catur -> (mm/px, sharpness, gray_mean, pesan).

    Metode mm/px = tes terang 10L. sharpness = variansi Laplacian (makin
    besar makin tajam); gray_mean = rata-rata kecerahan (proxy cahaya).
    Keduanya dipakai untuk uji: apakah mm/px berubah kalau focus atau
    cahaya berubah.
    """
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None, None, None, "GAGAL baca file"
    sharp = sharpness(gray)
    gmean = float(gray.mean())
    cols, rows = pattern
    ok, corners = cv2.findChessboardCornersSB(
        gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None, sharp, gmean, "pola TIDAK terdeteksi"
    pts = corners.reshape(rows, cols, 2)
    vals = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            top = np.linalg.norm(pts[r, c + 1] - pts[r, c])
            bot = np.linalg.norm(pts[r + 1, c + 1] - pts[r + 1, c])
            lef = np.linalg.norm(pts[r + 1, c] - pts[r, c])
            rig = np.linalg.norm(pts[r + 1, c + 1] - pts[r, c + 1])
            mx = square_mm / ((top + bot) / 2)
            my = square_mm / ((lef + rig) / 2)
            vals.append((mx + my) / 2)
    return float(np.median(vals)), sharp, gmean, f"OK n_kotak={len(vals)}"


def parse_pattern(text):
    """'6,4' -> (6, 4)."""
    try:
        cols, rows = text.replace("x", ",").split(",")
        cols, rows = int(cols), int(rows)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"pola harus 'kolom,baris' (mis. 6,4), bukan {text!r}")
    if cols < 2 or rows < 2:
        raise argparse.ArgumentTypeError(
            "pola minimal 2x2")
    return (cols, rows)


def collect_files(photos, folder):
    files = list(photos)
    if folder:
        for ext in ("*.png", "*.jpg", "*.jpeg",
                    "*.PNG", "*.JPG", "*.JPEG"):
            files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(set(files))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Kalibrasi mm/px dari foto papan catur. "
                    "Cara pakai yang dianjurkan: 2 foto, satu kertas "
                    "horizontal (hor) dan satu vertikal (ver), kertas "
                    "diputar 90 derajat — median dari keduanya meratakan "
                    "bias arah x vs y dan mengurangi noise deteksi sudut. "
                    "Satu foto tetap boleh, tapi 2 lebih bagus.",
        epilog="Contoh:\n"
               "  python calib.py hor.png ver.png\n"
               "  python calib.py foto_calib.png\n"
               "  python calib.py --folder D:/calib_4l\n"
               "Nilai akhir (median) dipakai ke script ukur, misal:\n"
               "  python ukur_satu_with_model.py --input foto.png "
               "--mm-px 0.08162",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*", default=[],
                    help="path foto papan catur (minimal 1); "
                         "bila 2 foto, urutan = hor lalu ver")
    ap.add_argument("--folder", default=None,
                    help="folder berisi foto papan catur (.png/.jpg); "
                         "boleh digabung dengan path positional")
    ap.add_argument("--square-mm", type=float, default=DEFAULT_SQUARE_MM,
                    help="sisi satu kotak papan catur, mm "
                         f"(default: {DEFAULT_SQUARE_MM})")
    ap.add_argument("--pattern", type=parse_pattern,
                    default=DEFAULT_PATTERN,
                    help="pola sudut papan catur 'kolom,baris' "
                         "(default: 6,4)")
    args = ap.parse_args(argv)

    files = collect_files(args.photos, args.folder)
    if not files:
        print("ERROR: tidak ada foto. Beri minimal 1 path, misal:\n"
              "  python calib.py hor.png ver.png",
              file=sys.stderr)
        return 2

    # Label hor/ver sesuai urutan argumen bila tepat 2 foto.
    labels = ["hor", "ver"] if len(files) == 2 else [""] * len(files)
    vals = []
    sharps = []
    n_fail = 0
    for f, label in zip(files, labels):
        mmpp, sharp, gmean, log = board_mmpp(f, args.square_mm,
                                             args.pattern)
        tag = f"[{label}] " if label else ""
        if mmpp is None:
            print(f"{tag}{f}: GAGAL — {log} "
                  f"(sharp={sharp:.1f} gray={gmean:.1f})", flush=True)
            n_fail += 1
        else:
            print(f"{tag}{f}: mm/px = {mmpp:.5f} "
                  f"sharp={sharp:.1f} gray={gmean:.1f} ({log})",
                  flush=True)
            if sharp < 20:
                print(f"  PERINGATAN: foto ini BLUR (sharp {sharp:.1f} "
                      f"< 20) — mm/px bisa meleset. Ulangi dengan focus "
                      f"yang tajam (tombol A di calib_per_res.py).",
                      flush=True)
            vals.append(mmpp)
            sharps.append(sharp)
    if not vals:
        print("TIDAK ADA mm/px: semua foto gagal.", file=sys.stderr)
        return 1
    if len(vals) > 1:
        med = float(np.median(vals))
        spread = (max(vals) - min(vals)) / med * 100.0
        print(f"median mm/px = {med:.5f} (dari {len(vals)} foto)",
              flush=True)
        print(f"Nilai untuk --mm-px: {med:.5f}", flush=True)
        print(f"rentang mm/px = {min(vals):.5f}..{max(vals):.5f} "
              f"({spread:.2f}% dari median)", flush=True)
        if spread > 0.5:
            print("  PERINGATAN: mm/px berubah >0,5% antar foto. "
                  "Penyebabnya biasanya focus beda (foto blur) atau "
                  "cahaya beda (deteksi sudut bergeser) atau kertas "
                  "tidak di bidang yang sama. Cek sharpness di atas; "
                  "foto yang blur / cahaya ekstrem jangan dipakai.",
                  flush=True)
        if len(sharps) > 1 and max(sharps) > 0:
            s_spread = (max(sharps) - min(sharps)) / max(sharps) * 100.0
            if s_spread > 50:
                print(f"  PERINGATAN: ketajaman jauh beda antar foto "
                      f"({min(sharps):.1f}..{max(sharps):.1f}). "
                      f"Foto yang paling blur kurang bisa dipercaya.",
                      flush=True)
    else:
        print(f"mm/px = {vals[0]:.5f} (1 foto; 2 foto hor+ver lebih bagus)",
              flush=True)
        print(f"Nilai untuk --mm-px: {vals[0]:.5f}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
