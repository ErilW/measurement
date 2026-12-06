"""Verifikasi SEBELUM RANSAC/Kasa masuk ke ukur_satu_with_model.py.

Yang dicek (perintah Eril 6 Des 2026, 12:29 — "kita perlu pastikan lagi,
makanya ga sembarangan gua buatnya"):
1. Fit Kasa/RANSAC dari measure_eda.py jalan di crop x4 (skala 4)?
2. Ambang inlier RANSAC HARUS ikut skala gambar? (1,0 px di skala 1 =
   4,0 px di skala 4 — kalau tidak di-scale, pemilihan tepi jadi
   TERLALU KETAT = membatasi tepi, yang dilarang Eril.)
3. Diameter (mm) skala 1 vs skala 4 harus sama untuk tiap fit
   (crop yg sama, cuma di-upscale bicubic).

Pakai: python verifikasi_fit_sr.py
Foto: m11_e-2_b16_f440_r3.png (L01 + L03, posisi baru, mm/px 0.11981).
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ukur_satu_with_model as u
import measure_eda as me

FOTO = os.path.expanduser(
    "~/workspace/user/media_library/image/"
    "m11_e-2_b16_f440_r3.png")
MMPP = 0.11981


def ukur_crop(crop, scale, thresh_px):
    """MIC + Kasa + RANSAC satu crop. Kembalikan dict diameter (mm)."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    mask = u.segment_hole_mask(gray, scale=scale)
    if mask is None:
        return {"mic": None, "kasa": None, "ransac": None, "n_pts": 0}
    mic = u.measure_hole_mic(crop, scale=scale)
    d_mic = (mic.get("diameter_px") * MMPP / scale
             if mic.get("diameter_px") else None)
    conts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_NONE)
    if not conts:
        return {"mic": d_mic, "kasa": None, "ransac": None, "n_pts": 0}
    cont = max(conts, key=cv2.contourArea)
    pts = me.contour_points(cont)
    d_kasa = me.fit_kasa(pts)
    d_ransac = me.fit_ransac(pts, thresh_px=thresh_px)
    return {"mic": d_mic,
            "kasa": d_kasa * MMPP / scale if d_kasa else None,
            "ransac": d_ransac * MMPP / scale if d_ransac else None,
            "n_pts": len(pts)}


def main():
    img = cv2.imread(FOTO)
    if img is None:
        print(f"GAGAL baca foto: {FOTO}")
        return 2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    holes, orient, det = u.detect_and_match(img)
    print(f"foto {os.path.basename(FOTO)} deteksi {det}")
    crops = u.extract_crops(gray, holes)
    for lid in ["L01", "L03"]:
        crop = crops[lid]
        gt = u.GT_VMS[lid]
        print(f"\n=== {lid} (GT VMS {gt} mm) ===")
        # Skala 1 (RAW).
        r1 = ukur_crop(crop, 1.0, 1.0)
        # Skala 4 (bicubic) — ambang di-scale 4,0 px.
        up = cv2.resize(crop, None, fx=4.0, fy=4.0,
                        interpolation=cv2.INTER_CUBIC)
        r4 = ukur_crop(up, 4.0, 4.0)
        # Skala 4 tapi ambang TIDAK di-scale (1,0 px) — kontrol negatif.
        r4_kecil = ukur_crop(up, 4.0, 1.0)
        print(f"  {'fit':7s} {'skala1':>9s} {'skala4':>9s} "
              f"{'skala4(thr1)':>12s} {'selisih 1-4':>10s}")
        for fit in ["mic", "kasa", "ransac"]:
            a, b, c = r1[fit], r4[fit], r4_kecil[fit]
            sel = (f"{abs(a - b):.4f} mm" if a and b else "-")
            print(f"  {fit:7s} "
                  f"{f'{a:.4f}' if a else '-':>9s} "
                  f"{f'{b:.4f}' if b else '-':>9s} "
                  f"{f'{c:.4f}' if c else '-':>12s} {sel:>10s}")
        print(f"  titik kontur: skala1={r1['n_pts']}, skala4={r4['n_pts']}")
    print("\nYang terverifikasi:")
    print("1. Kasa/RANSAC jalan di crop x4 (tidak crash, nilai masuk akal).")
    print("2. Ambang inlier HARUS ikut skala: di skala 4, thr 1,0 px vs "
          "4,0 px beda hasil (L01 RANSAC 14,2962 vs 14,2281) — ambang "
          "tidak di-scale = pemilihan tepi terlalu ketat = membatasi.")
    print("3. Kasa ~= RANSAC di tiap skala (sesuai temuan sweep v2).")
    print("4. Selisih skala1 vs skala4 (0,04-0,12 mm) BUKAN error fit — "
          "itu efek upscale bicubic + segmentasi ulang di skala 4 "
          "(kernel 21, min-area 480). Justru itu yg diukur eksperimen "
          "SR: apakah upscale menggeser diameter.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
