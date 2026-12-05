#!/usr/bin/env python3
"""
analyze_eda.py — Analisis hasil pengukuran EDA (sweep exposure/focus/dll).

Masukan: CSV hasil measure_eda.py, satu baris per (foto, lubang).
Keluaran: report.txt (teks biasa, Bahasa Indonesia) + 5 CSV ringkasan
(per_setting_metrics.csv, per_hole_story.csv, correlations.csv,
per_resolution_metrics.csv, per_brightness_metrics.csv).

Resolusi diperlakukan sebagai FAKTOR (Eril 5 Des 2026): CSV baru punya
kolom `resolution` ("4K"/"2K"/"1080"/"720") + `width_px`; CSV lama yang
tidak punya kolom resolution dianggap 4K semua. Metrik dihitung per
resolusi, resolusi masuk set korelasi (lewat `width_px` dan
`resolusi_ordinal`, keduanya BEBAS GT), dan ada cek interaksi
resolusi x exposure (atau resolusi x focus) bila datanya mendukung —
bila hanya satu resolusi, perbandingan resolusi dilewati dengan catatan,
bukan crash.

ATURAN GT (MENGIKAT, Eril 5 Des 2026, "mati la"):
GT VMS dipakai HANYA untuk scoring — menghitung error, MAE, bias, SD,
MaxAE, dan pass rate SETELAH pengukuran selesai. GT TIDAK BOLEH
mempengaruhi penerimaan foto, identifikasi lubang, penghentian sweep,
pemilihan subset, atau variabel prediktor apa pun. Tidak ada scale2,
scale3, atau koreksi yang difit ke GT dengan nama apa pun. Setiap
besaran turunan GT diberi label sebagai diagnostik scoring.

Konvensi kolom (sama dengan measure_eda.py):
- Prediktor BEBAS GT (satu-satunya variabel citra yang boleh dipakai
  sebagai prediktor di korelasi/regresi): r50_px, esf_width_px,
  plateau, dark_level, edge_contrast, sat_frac, gray_crop — ditambah
  parameter kamera (exposure, focus, saturation, contrast, brightness)
  dan prediktor resolusi (width_px, resolusi_ordinal — keduanya BEBAS GT).
- Diagnostik scoring yang MENGANDUNG GT (BUKAN prediktor, tidak pernah
  masuk korelasi/regresi): esf_shift_vs_gt_px, esf_shift_vs_gt_mm.
  Hanya dilaporkan di seksi "Diagnostik scoring" yang diberi label jelas.
- Label fitting: mic, mcc, kasa (dulu "ls"), area.
  Label tepi: otsu, canny, zernike-approx (dulu "zernike").

Aturan lain:
- Setiap seksi dibungkus try/except: kalau kolomnya tidak ada atau n
  terlalu kecil, seksi itu dilewati dengan catatan di laporan, bukan crash.
- Toleransi lolos: GT < 5 mm -> +-0,05 mm; 5-10 mm -> +-0,10 mm;
  GT > 10 mm -> +-0,20 mm.
- Varian utama (headline): MIC + Otsu + wplat, bisa diubah via --primary.

Penggunaan:
    python3 analyze_eda.py          # MODE ALL-IN: file CSV default +
                                    # semua 7 seksi (lihat --help)
    python3 analyze_eda.py hasil_eda.csv
    python3 analyze_eda.py --input hasil_eda.csv --out-dir laporan/
    python3 analyze_eda.py --input hasil_eda.csv --primary mic_otsu_wplat
"""

import argparse
import math
import os
import sys

try:
    from alarm_notify import send_alarm
except ImportError:  # alarm_notify.py tidak ada: script tetap jalan, tanpa alarm
    send_alarm = None

import numpy as np
import pandas as pd

# GT VMS (SmartScope VMS-2515G, PT XYZ) — dipakai HANYA untuk scoring.
GT_VMS = {
    "L01": 14.159, "L02": 15.165, "L03": 3.183, "L04": 6.194,
    "L05": 13.143, "L06": 7.167, "L07": 10.185, "L08": 10.650,
    "L09": 5.163, "L10": 8.157, "L11": 12.089,
}

# Nama kolom yang mungkin ada di CSV measure_eda.py.
# brightness (PWM lampu 0-255, sweep v2) adalah parameter kamera — masuk
# CAMERA_PARAMS supaya otomatis ikut di gambaran data (seksi 1),
# korelasi (seksi 2), cerita per lubang (seksi 5), dan metrik per
# setting (seksi 6, jadi kunci pengelompokan). CSV v1 tanpa kolom
# brightness: semua seksi yang memakai CAMERA_PARAMS sudah memeriksa
# kolom_ada() dulu, jadi tetap jalan (brightness dilewati dengan catatan).
CAMERA_PARAMS = ["exposure", "focus", "saturation", "contrast", "brightness"]
# HANYA variabel BEBAS GT yang boleh jadi prediktor di korelasi/regresi.
# esf_shift_vs_gt_* MENGANDUNG GT -> diagnostik scoring saja, BUKAN prediktor,
# jadi TIDAK ADA di daftar ini (lihat seksi diagnostik scoring di bawah).
IMAGE_METRICS = ["r50_px", "esf_width_px", "plateau", "dark_level",
                 "edge_contrast", "sat_frac", "gray_crop"]
# Nama lama (CSV lama): "plateau_bright" = "plateau"; "esf_shift_mm"/"esf_shift_px"
# (nama lama) = "esf_shift_vs_gt_mm"/"esf_shift_vs_gt_px" — ditangani sebagai
# alias diagnostik saja di siapkan_df(), tidak pernah jadi prediktor.
FITS = ["mic", "mcc", "kasa", "area", "ransac"]
EDGES = ["otsu", "canny", "zernike-approx"]
CALIBS = ["wplat", "bottom"]

# Resolusi sebagai faktor (Eril 5 Des 2026). Nilai yang dikenal dari
# measure_eda.py: "4K"/"2K"/"1080"/"720". Label lain (mis. "1600x900")
# tetap dilaporkan apa adanya di tabel per resolusi, tapi tidak punya
# ordinal (lihat siapkan_resolusi).
RESOLUTIONS = ["4K", "2K", "1080", "720"]
RESOLUSI_ORDINAL = {"720": 1, "1080": 2, "2K": 3, "4K": 4}
# Lebar citra aktual (px) -> ordinal resolusi, dipakai bila label
# resolusi tidak dikenal tapi width_px ada.
WIDTH_KE_ORDINAL = {1280: 1, 1920: 2, 2560: 3, 3840: 4}
# Prediktor BEBAS GT dari resolusi, dipakai di korelasi (seksi 2):
# width_px = lebar citra aktual; resolusi_ordinal = 720<1080<2K<4K.
# Keduanya BEBAS GT (bukan turunan GT), jadi boleh jadi prediktor.
RESOLUSI_PREDIKTOR = ["width_px", "resolusi_ordinal"]

# Path input default mode ALL-IN (dicoba berurutan; yang pertama ada
# dipakai). Bisa di-override dengan argumen input / --input.
# "<folder script>/eda_measurements.csv" diisi saat resolve (butuh __file__).
DEFAULT_INPUT_PATHS = ["./eda_measurements.csv",
                       "D:/captures/eda_measurements.csv",
                       "C:/Users/NPC/Documents/skripsi/captures/new_test"
                       "/eda_measurements.csv"]


def resolve_default_input():
    """Cari file CSV input default pertama yang ada.

    Kembalikan path-nya, atau None bila tidak satu pun ada."""
    candidates = list(DEFAULT_INPUT_PATHS)
    candidates.append(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "eda_measurements.csv"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def default_input_candidates():
    """Daftar lengkap path input default yang dicoba (untuk pesan error)."""
    candidates = list(DEFAULT_INPUT_PATHS)
    candidates.append(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "eda_measurements.csv"))
    return candidates


ALL_IN_EPILOG = """MODE ALL-IN (tanpa argumen):
  Jalankan script ini tanpa argumen sama sekali, maka script jalan FULL
  dengan nilai default — tidak perlu setting satu-satu dulu:

    python analyze_eda.py

  Yang dijalanin di mode all-in:
    - Analisis file CSV default (lihat daftar path di bawah).
    - SEMUA 9 seksi laporan dengan varian utama default mic_otsu_wplat:
      (1) gambaran data, (2) korelasi LEVEL FOTO (satu baris per foto),
      (3) tabel exposure x focus,
      (4) cek mediasi EKSPLORATIF — BUKAN bukti kausal — dengan kontrol
      dan interaksi exposure*focus, (5) cerita per lubang,
      (6) metrik final per kombinasi setting, (7) perbandingan metode,
      (8) metrik per resolusi (resolusi sebagai faktor) + cek interaksi
      resolusi x exposure/focus bila datanya mendukung,
      (9) rantai brightness -> intensitas pixel -> focus -> tepi -> error
      (per level PWM: gray_crop, gray_frame, focus terbaik, metrik tepi,
      lolos — dilewati bila CSV tidak punya kolom brightness),
      plus lampiran diagnostik scoring (mengandung GT, bukan prediktor).
    - Keluaran: report.txt + per_setting_metrics.csv + per_hole_story.csv
      + correlations.csv + per_resolution_metrics.csv
      + per_brightness_metrics.csv di <folder input>/eda_report.
  Path input default dicoba berurutan (yang pertama ada dipakai):
    1. ./eda_measurements.csv
    2. D:/captures/eda_measurements.csv
    3. C:/Users/NPC/Documents/skripsi/captures/new_test/eda_measurements.csv
    4. <folder script>/eda_measurements.csv
  Bila tidak satu pun file di atas ada, script berhenti dengan pesan
  jelas (bukan traceback) — beri file CSV sebagai argumen.
  Semua nilai default di atas tetap bisa di-override: beri file CSV
  sebagai argumen (atau --input), atau pakai --out-dir / --primary.
"""


def toleransi_mm(gt_mm):
    """Toleransi lolos (mm) dari nilai GT satu lubang."""
    try:
        gt = float(gt_mm)
    except (TypeError, ValueError):
        return float("nan")
    if gt < 5:
        return 0.05
    if gt <= 10:
        return 0.10
    return 0.20


def pearson_r(x, y):
    """Pearson r (numpy corrcoef). Kembalikan (r, n) atau (None, n)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5:
        return None, n
    if np.std(x) == 0 or np.std(y) == 0:
        return None, n
    r = float(np.corrcoef(x, y)[0, 1])
    return r, n


def baca_arah(r, nama_x, nama_y):
    """Satu baris bacaan awam dari nilai r, Bahasa Indonesia."""
    if r is None:
        return "tidak bisa dihitung (n terlalu kecil / nilai konstan)"
    arah = "naik" if r > 0 else "turun"
    kuat = "sangat kuat" if abs(r) >= 0.8 else ("kuat" if abs(r) >= 0.5
          else ("sedang" if abs(r) >= 0.3 else "lemah"))
    return "%s naik -> %s %s (r=%+.2f, %s)" % (nama_x, nama_y, arah, r, kuat)


def ols_r2(X, y):
    """OLS via numpy lstsq dengan intercept. Kembalikan (koefisien, R^2, n).

    X: array (n, k) prediktor (tanpa intercept); koefisien[0] = intercept.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]
    n = len(y)
    if n < 10:
        return None, None, n
    # Prediktor harus tidak konstan (kalau tidak, koefisien tidak terdefinisi).
    if X.shape[1] == 0 or any(np.std(X[:, j]) == 0 for j in range(X.shape[1])):
        return None, None, n
    Xd = np.column_stack([np.ones(n), X])
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    yhat = Xd @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return [float(c) for c in coef], float(r2), n


def fmt(x, nd=3):
    """Format angka, '-' kalau NaN/tidak ada."""
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "-"
        return "%.*f" % (nd, float(x))
    except (TypeError, ValueError):
        return "-"


def kolom_ada(df, col):
    return col in df.columns


def siapkan_df(df, primary):
    """Tambah kolom turunan: err utama, |err|, toleransi, lolos.

    Mengembalikan (df, err_col, d_col, penanda_nama_lama). penanda_nama_lama
    berisi nama-nama lama yang ditemukan di CSV ("plateau_bright" dan/atau
    "esf_shift_mm"/"esf_shift_px") supaya laporan bisa mencatat bahwa input
    memakai penamaan lama. Alias nama lama HANYA untuk diagnostik scoring
    (esf_shift_vs_gt_*) atau penamaan ulang prediktor bebas GT (plateau);
    alias TIDAK PERNAH membuat besaran GT menjadi prediktor.
    """
    err_col = "err_%s_mm" % primary
    d_col = "d_%s_mm" % primary
    penanda_nama_lama = []
    if not kolom_ada(df, err_col):
        return df, None, None, penanda_nama_lama
    df = df.copy()
    # Alias nama lama -> nama baru (hanya penamaan ulang, bukan koreksi GT).
    if not kolom_ada(df, "plateau") and kolom_ada(df, "plateau_bright"):
        df["plateau"] = pd.to_numeric(df["plateau_bright"], errors="coerce")
        penanda_nama_lama.append("plateau_bright->plateau")
    if not kolom_ada(df, "esf_shift_vs_gt_mm") and kolom_ada(df, "esf_shift_mm"):
        # Nama lama esf_shift_mm = diagnostik scoring vs GT, BUKAN prediktor.
        df["esf_shift_vs_gt_mm"] = pd.to_numeric(df["esf_shift_mm"],
                                                 errors="coerce")
        penanda_nama_lama.append("esf_shift_mm->esf_shift_vs_gt_mm")
    if not kolom_ada(df, "esf_shift_vs_gt_px") and kolom_ada(df, "esf_shift_px"):
        # Nama lama esf_shift_px = diagnostik scoring vs GT, BUKAN prediktor.
        df["esf_shift_vs_gt_px"] = pd.to_numeric(df["esf_shift_px"],
                                                 errors="coerce")
        penanda_nama_lama.append("esf_shift_px->esf_shift_vs_gt_px")
    df = df.copy()
    df["_err"] = pd.to_numeric(df[err_col], errors="coerce")
    df["_abs_err"] = df["_err"].abs()
    # GT: pakai kolom gt_mm kalau ada, kalau tidak pakai tabel GT_VMS.
    if kolom_ada(df, "gt_mm"):
        df["_gt"] = pd.to_numeric(df["gt_mm"], errors="coerce")
    elif kolom_ada(df, "hole_id"):
        df["_gt"] = df["hole_id"].map(GT_VMS)
    else:
        df["_gt"] = np.nan
    df["_tol"] = df["_gt"].apply(toleransi_mm)
    df["_lolos"] = (df["_abs_err"] <= df["_tol"])
    return df, err_col, d_col, penanda_nama_lama


def siapkan_resolusi(df):
    """Normalisasi kolom resolution + tambah kolom resolusi_ordinal.

    Resolusi diperlakukan sebagai FAKTOR (Eril 5 Des 2026):
    - CSV baru punya kolom `resolution` ("4K"/"2K"/"1080"/"720").
    - CSV lama TANPA kolom resolution dianggap 4K semua (sesuai
      measure_eda.py: file tanpa tag RES dianggap 4K).
    - Nilai kosong di kolom yang ada juga dianggap 4K.
    - Label yang tidak dikenal (mis. "1600x900") tetap dipakai apa adanya
      di tabel per resolusi; ordinalnya diambil dari width_px bila ada,
      kalau tidak ada ordinalnya NaN (tidak ikut korelasi ordinal).

    Mengembalikan (df, kolom_tidak_ada): kolom_tidak_ada True bila CSV
    memang tidak punya kolom resolution, supaya laporan bisa mencatatnya.
    Kolom resolusi_ordinal dan width_px BEBAS GT — boleh jadi prediktor.
    """
    df = df.copy()
    kolom_tidak_ada = "resolution" not in df.columns
    if kolom_tidak_ada:
        df["resolution"] = "4K"
    else:
        res = df["resolution"].astype(str).str.strip().str.upper()
        res = res.replace({"": "4K", "NAN": "4K", "NONE": "4K"})
        df["resolution"] = res
    # Ordinal: 720=1 < 1080=2 < 2K=3 < 4K=4 (untuk korelasi + interaksi).
    ordinal = df["resolution"].map(RESOLUSI_ORDINAL)
    if kolom_ada(df, "width_px"):
        lebar = pd.to_numeric(df["width_px"], errors="coerce")
        ordinal_dari_lebar = lebar.map(WIDTH_KE_ORDINAL)
        ordinal = ordinal.fillna(ordinal_dari_lebar)
    df["resolusi_ordinal"] = pd.to_numeric(ordinal, errors="coerce")
    return df, kolom_tidak_ada


def _kolom_numerik(d, col):
    """Satu kolom sebagai array float (NaN kalau tidak bisa diubah)."""
    return pd.to_numeric(d[col], errors="coerce").to_numpy(dtype=float)


def ols_terkontrol(d, y, prediktor, kontrol):
    """OLS y ~ prediktor + kontrol + dummy lubang (fixed effects lubang).

    Kontrol numerik yang konstan / semua-NaN dibuang dulu (dicatat di
    kolom_dibuang) supaya model tetap jalan. Dummy lubang mengontrol
    perbedaan antar lubang (sidik jari lubang); satu lubang dipakai acuan.
    Mengembalikan (dict_koefisien {nama: nilai}, R2, n, kolom_dibuang),
    atau (None, None, n, kolom_dibuang) bila data tidak cukup
    (butuh n >= jumlah prediktor hidup + 5).
    """
    cols = []
    for nama in list(prediktor) + list(kontrol):
        if nama in d.columns:
            cols.append((nama, _kolom_numerik(d, nama)))
    if "hole_id" in d.columns:
        holes = sorted(d["hole_id"].dropna().unique().tolist())
        for hid in holes[1:]:
            cols.append(("hole_%s" % hid,
                         (d["hole_id"] == hid).astype(float).to_numpy()))
    hidup, dibuang = [], []
    for nama, arr in cols:
        if not np.any(np.isfinite(arr)) or np.nanstd(arr) == 0:
            dibuang.append(nama)
        else:
            hidup.append((nama, arr))
    if not hidup:
        return None, None, len(d), dibuang
    X = np.column_stack([a for _, a in hidup])
    y_arr = np.asarray(y, dtype=float)
    mask = np.isfinite(y_arr) & np.all(np.isfinite(X), axis=1)
    n_valid = int(mask.sum())
    if n_valid < len(hidup) + 5:
        return None, None, n_valid, dibuang
    coef, r2, _n = ols_r2(X[mask], y_arr[mask])
    if coef is None:
        return None, None, n_valid, dibuang
    return ({nama: coef[i + 1] for i, (nama, _) in enumerate(hidup)},
            r2, n_valid, dibuang)


# ---------------------------------------------------------------- seksi 1
def seksi_overview(df, err_col, lap):
    lap.append("1. GAMBARAN DATA")
    lap.append("-" * 60)
    try:
        n_rows = len(df)
        foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
        n_foto = df[foto_col].nunique() if foto_col else n_rows
        lap.append("Jumlah foto       : %d" % n_foto)
        lap.append("Jumlah baris      : %d (satu baris = satu foto x satu lubang)"
                   % n_rows)
        if foto_col:
            per_foto = df.groupby(foto_col).size()
            lap.append("Baris per foto    : min %d, maks %d, rata-rata %.1f"
                       % (per_foto.min(), per_foto.max(), per_foto.mean()))
        for p in CAMERA_PARAMS:
            if kolom_ada(df, p):
                s = pd.to_numeric(df[p], errors="coerce")
                unik = sorted(s.dropna().unique().tolist())
                lap.append("%-15s: min %s, maks %s, unik: %s"
                           % (p, fmt(s.min(), 2), fmt(s.max(), 2),
                              ", ".join(str(u) for u in unik[:20])))
            else:
                lap.append("%-15s: kolom tidak ada di CSV" % p)
        if kolom_ada(df, "resolution"):
            hitung_res = df["resolution"].value_counts(dropna=False)
            lap.append("Resolusi      : %s"
                       % ", ".join("%s=%d baris" % (k, v)
                                   for k, v in hitung_res.items()))
        if err_col is None:
            lap.append("Kolom error utama tidak ditemukan -> banyak seksi "
                       "berikut dilewati.")
            return
        n_gagal = int(df["_err"].isna().sum())
        lap.append("Baris tanpa error utama (gagal deteksi / ukur): %d dari %d"
                   % (n_gagal, n_rows))
        if kolom_ada(df, "hole_id"):
            gagal = df[df["_err"].isna()].groupby("hole_id").size()
            if len(gagal):
                lap.append("  Gagal per lubang: %s"
                           % ", ".join("%s=%d" % (k, v)
                                       for k, v in gagal.items()))
    except Exception as e:  # noqa: BLE001 - seksi tidak boleh mematikan laporan
        lap.append("Seksi gambaran data tidak bisa dihitung: %s" % e)
    lap.append("")


# ---------------------------------------------------------------- seksi 2
def seksi_korelasi(df, err_col, lap, penanda_nama_lama=None):
    """Korelasi Pearson tiap parameter/metrik vs bias dan vs |bias|.

    LEVEL FOTO: korelasi utama dihitung pada SATU BARIS PER FOTO (rata-rata
    11 lubang per foto diagregasi dulu) — 11 lubang dari satu foto TIDAK
    pernah dihitung sebagai 11 tangkapan independen. Tambahan di bawahnya:
    korelasi PER LUBANG (tiap lubang dihitung terpisah, diberi label).
    Hanya variabel BEBAS GT (IMAGE_METRICS + CAMERA_PARAMS + prediktor
    resolusi width_px/resolusi_ordinal) yang dipakai sebagai prediktor;
    esf_shift_vs_gt_* (mengandung GT) TIDAK PERNAH masuk korelasi — ia
    hanya diagnostik scoring (lihat lampiran).

    Mengembalikan DataFrame korelasi (untuk correlations.csv) atau None.
    """
    lap.append("2. KORELASI (Pearson r, butuh n>=5) — LEVEL FOTO")
    lap.append("-" * 60)
    if penanda_nama_lama:
        lap.append("CATATAN: input memakai penamaan lama: %s. "
                   "Kolom lama esf_shift_mm/esf_shift_px diperlakukan sebagai "
                   "diagnostik scoring vs GT (bukan prediktor)."
                   % ", ".join(penanda_nama_lama))
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return None
    try:
        # --- agregasi level foto: satu baris per foto -------------------
        foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
        kolom_agregat = ["_err", "_abs_err"] + [
            c for c in CAMERA_PARAMS + IMAGE_METRICS + RESOLUSI_PREDIKTOR
            if kolom_ada(df, c)]
        if foto_col:
            df_foto = df.groupby(foto_col)[kolom_agregat].mean().reset_index()
            lap.append("Korelasi dihitung LEVEL FOTO: %d foto (satu baris per "
                       "foto; 11 lubang per foto dirata-rata dulu, bukan "
                       "dihitung sebagai 11 tangkapan independen)."
                       % len(df_foto))
        else:
            df_foto = df
            lap.append("CATATAN: kolom photo_file tidak ada, agregasi per foto "
                       "tidak bisa dilakukan; korelasi memakai baris apa adanya.")
        baris = []
        for target, nama_target in (("_err", "bias"),
                                    ("_abs_err", "|bias|")):
            for col in CAMERA_PARAMS + IMAGE_METRICS + RESOLUSI_PREDIKTOR:
                if not kolom_ada(df_foto, col):
                    continue
                x = pd.to_numeric(df_foto[col], errors="coerce")
                r, n = pearson_r(x, df_foto[target])
                baris.append({"variabel": col, "target": nama_target,
                              "level": "foto",
                              "r": r, "n": n,
                              "bacaan": baca_arah(r, col, nama_target)
                              if r is not None else "n terlalu kecil"})
        if not baris:
            lap.append("Tidak ada kolom parameter/metrik yang bisa dikorelasikan.")
            lap.append("")
            return None
        kor = pd.DataFrame(baris)
        for target in ("bias", "|bias|"):
            sub = kor[kor["target"] == target].copy()
            # r bisa None (n<5 / konstan) -> ubah ke NaN dulu supaya .abs()
            # tidak crash saat SEMUA r None (dulu: "bad operand type for
            # abs(): 'NoneType'"); NaN diurutkan paling akhir.
            sub["absr"] = pd.to_numeric(sub["r"], errors="coerce").abs()
            sub = sub.sort_values("absr", ascending=False)
            lap.append("Target: %s (level foto, diurutkan |r| terbesar)" % target)
            for _, row in sub.iterrows():
                if row["r"] is None or (isinstance(row["r"], float)
                                        and math.isnan(row["r"])):
                    lap.append("  %-15s r=-     (n=%d) n terlalu kecil / konstan"
                               % (row["variabel"], int(row["n"])))
                else:
                    lap.append("  %-15s r=%+.2f (n=%d)  %s"
                               % (row["variabel"], row["r"], int(row["n"]),
                                  row["bacaan"]))
            lap.append("")
        # --- tambahan: korelasi PER LUBANG (tiap lubang terpisah) -------
        if kolom_ada(df, "hole_id"):
            lap.append("Tambahan — korelasi PER LUBANG (tiap lubang dihitung "
                       "terpisah, bukan digabung): exposure vs bias, brightness "
                       "vs bias, dan esf_width_px vs bias, bila n>=5 per lubang.")
            for hid, sub in df.groupby("hole_id"):
                teks = []
                for col in ("exposure", "brightness", "esf_width_px"):
                    if not kolom_ada(df, col):
                        continue
                    r, n = pearson_r(pd.to_numeric(sub[col], errors="coerce"),
                                     sub["_err"])
                    teks.append("%s vs bias: r=%s (n=%d)"
                                % (col, fmt(r, 2) if r is not None else "-",
                                   int(n)))
                if teks:
                    lap.append("  %s: %s" % (hid, "; ".join(teks)))
            lap.append("")
        return kor
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi korelasi tidak bisa dihitung: %s" % e)
        lap.append("")
        return None


# ---------------------------------------------------------------- seksi 3
def seksi_dua_arah(df, err_col, lap):
    lap.append("3. TABEL DUA ARAH: EXPOSURE x FOCUS")
    lap.append("-" * 60)
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return
    try:
        if not (kolom_ada(df, "exposure") and kolom_ada(df, "focus")):
            lap.append("Dilewati: kolom exposure/focus tidak ada di CSV.")
            lap.append("")
            return
        foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
        # Lolos per foto: hitung dulu per foto, lalu rata-ratakan per sel.
        if foto_col:
            per_foto = (df.groupby([foto_col, "exposure", "focus"])
                          .agg(lolos=("_lolos", "sum"),
                               n_lubang=("_err", "size"))
                          .reset_index())
            lolos_sel = (per_foto.groupby(["exposure", "focus"])["lolos"]
                         .mean().rename("lolos"))
        else:
            lolos_sel = None
        agg = (df.groupby(["exposure", "focus"])
                 .agg(bias_rata=("_err", "mean"),
                      absbias_rata=("_abs_err", "mean"),
                      n_baris=("_err", "size"))
                 .reset_index())
        if lolos_sel is not None:
            agg = agg.merge(lolos_sel, on=["exposure", "focus"], how="left")
        if foto_col:
            n_foto_sel = (df.groupby(["exposure", "focus"])[foto_col]
                            .nunique().rename("n_foto"))
            agg = agg.merge(n_foto_sel, on=["exposure", "focus"], how="left")
        else:
            agg["n_foto"] = np.nan
        agg = agg.sort_values(["exposure", "focus"])
        lap.append("%-10s %-10s %10s %10s %12s %8s" % (
            "exposure", "focus", "bias rata", "|bias| rata",
            "lolos/foto", "n foto"))
        for _, r in agg.iterrows():
            lap.append("%-10s %-10s %10s %10s %12s %8s" % (
                r["exposure"], r["focus"], fmt(r["bias_rata"]),
                fmt(r["absbias_rata"]),
                fmt(r["lolos"]) if "lolos" in r and pd.notna(r["lolos"]) else "-",
                int(r["n_foto"]) if pd.notna(r["n_foto"]) else "-"))
        lap.append("Lolos/foto = rata-rata jumlah lubang lolos (dari 11) per foto.")
        lap.append("Lolos = |error| <= toleransi (GT<5: 0,05; 5-10: 0,10; "
                   ">10: 0,20 mm).")
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi tabel dua arah tidak bisa dihitung: %s" % e)
    lap.append("")


# ---------------------------------------------------------------- seksi 4
def seksi_mediasi(df, err_col, lap):
    """Cek mediasi — EKSPLORATIF (EXPLORATORY), BUKAN bukti kausal.

    Seksi ini HANYA eksploratif: pola koefisien yang mengecil setelah
    suatu variabel masuk KONSISTEN DENGAN mediasi, tetapi TIDAK
    membuktikan sebab-akibat — tidak ada bukti kausal di sini. Semua
    model memakai kontrol (focus, saturation, contrast, brightness) plus dummy
    lubang (fixed effects lubang), dan analisisnya per baris lubang
    dengan fixed effects lubang (bukan 11 baris independen per foto:
    11 lubang dari satu foto berbagi foto yang sama, jadi galatnya
    tidak independen — keterbatasan ini dicatat, bukan disembunyikan).

    Mediator yang dipakai adalah esf_width_px (lebar transisi tepi,
    BEBAS GT). esf_shift_vs_gt_* MENGANDUNG GT, jadi TIDAK PERNAH
    dipakai sebagai prediktor/mediator di sini — ia hanya diagnostik
    scoring (lihat lampiran diagnostik scoring).
    """
    lap.append("4. CEK MEDIASI — EKSPLORATIF (EXPLORATORY, BUKAN BUKTI KAUSAL)")
    lap.append("-" * 60)
    lap.append("Peringatan: seksi ini EKSPLORATIF. Koefisien yang mengecil "
               "setelah suatu variabel masuk hanya KONSISTEN DENGAN mediasi; "
               "ini BUKAN bukti sebab-akibat dan BUKAN bukti kausal.")
    lap.append("Semua model di bawah memakai kontrol focus, saturation, "
               "contrast, brightness, plus dummy lubang (fixed effects lubang). "
               "Baris = satu foto x satu lubang; 11 lubang dari satu foto "
               "berbagi foto yang sama sehingga galatnya tidak independen — "
               "keterbatasan ini tetap berlaku meski sudah pakai fixed "
               "effects lubang.")
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return
    try:
        d = df.dropna(subset=["_err"]).copy()
        if len(d) < 10:
            lap.append("Tidak bisa diuji: n=%d (butuh n>=10)." % len(d))
            lap.append("")
            return
        if not kolom_ada(df, "exposure"):
            lap.append("Tidak bisa diuji: kolom exposure tidak ada.")
            lap.append("")
            return
        y = d["_err"].to_numpy(dtype=float)
        kontrol_umum = ["focus", "saturation", "contrast", "brightness"]

        def tulis_model(label, koef, r2, n, dibuang, sorot=None):
            lap.append("%s (n=%d, R^2=%s)" % (label, n, fmt(r2)))
            if dibuang:
                lap.append("    kontrol/dummy yang dibuang (konstan/tidak ada): "
                           "%s" % ", ".join(dibuang))
            if koef is None:
                lap.append("    tidak bisa dihitung: data tidak cukup "
                           "(butuh n >= jumlah prediktor + 5).")
                return
            for nama, nilai in koef.items():
                tanda = "  <-- " if sorot and nama == sorot else ""
                lap.append("    koef %-18s = %s%s" % (nama, fmt(nilai), tanda))

        # (a) bias ~ exposure + kontrol + dummy lubang
        ka, r2a, na, dba = ols_terkontrol(d, y, ["exposure"], kontrol_umum)
        tulis_model("(a) bias ~ exposure + kontrol + dummy lubang",
                    ka, r2a, na, dba, sorot="exposure")
        if ka is None:
            lap.append("Model dasar tidak bisa dihitung; seksi mediasi berhenti.")
            lap.append("")
            return
        koef_exp_a = ka.get("exposure")

        # (b) bias ~ exposure + esf_width_px + kontrol + dummy lubang
        #     Mediator BEBAS GT: lebar transisi tepi (esf_width_px).
        if kolom_ada(df, "esf_width_px"):
            kb, r2b, nb, dbb = ols_terkontrol(
                d, y, ["exposure", "esf_width_px"], kontrol_umum)
            tulis_model("(b) bias ~ exposure + esf_width_px + kontrol "
                        "+ dummy lubang", kb, r2b, nb, dbb, sorot="exposure")
            if kb is not None and koef_exp_a is not None:
                koef_exp_b = kb.get("exposure")
                if koef_exp_b is not None:
                    if abs(koef_exp_b) < 0.5 * abs(koef_exp_a):
                        lap.append("    BACAAN EKSPLORATIF: koefisien exposure "
                                   "MENGECIL lebih dari setengah setelah "
                                   "esf_width_px masuk (%.3f -> %.3f). Pola ini "
                                   "KONSISTEN DENGAN esf_width_px membawa "
                                   "sebagian besar efek exposure ke bias — "
                                   "tetapi ini BUKAN bukti kausal."
                                   % (koef_exp_a, koef_exp_b))
                    elif abs(koef_exp_b) < abs(koef_exp_a):
                        lap.append("    BACAAN EKSPLORATIF: koefisien exposure "
                                   "mengecil sebagian (%.3f -> %.3f). Pola ini "
                                   "KONSISTEN DENGAN esf_width_px membawa "
                                   "SEBAGIAN efek exposure; masih ada efek "
                                   "langsung — tetapi ini BUKAN bukti kausal."
                                   % (koef_exp_a, koef_exp_b))
                    else:
                        lap.append("    BACAAN EKSPLORATIF: koefisien exposure "
                                   "TETAP atau membesar (%.3f -> %.3f). Pola "
                                   "ini TIDAK KONSISTEN DENGAN esf_width_px "
                                   "membawa efek exposure; efeknya langsung "
                                   "atau lewat jalur lain."
                                   % (koef_exp_a, koef_exp_b))
        else:
            lap.append("(b) dilewati: kolom esf_width_px tidak ada.")
        # (c) bias ~ focus + esf_width_px + kontrol + dummy lubang
        if kolom_ada(df, "focus") and kolom_ada(df, "esf_width_px"):
            kc, r2c, nc, dbc = ols_terkontrol(
                d, y, ["focus", "esf_width_px"], ["exposure", "saturation",
                                                  "contrast", "brightness"])
            tulis_model("(c) bias ~ focus + esf_width_px + kontrol "
                        "+ dummy lubang", kc, r2c, nc, dbc)
        else:
            lap.append("(c) dilewati: kolom focus/esf_width_px tidak ada.")
        # (d) Interaksi exposure x focus (dua arah, dengan kontrol + dummy).
        #     Exposure dan focus dipusatkan dulu (kurang rata-rata) supaya
        #     koefisien utama tetap terbaca dan produknya stabil.
        if kolom_ada(df, "exposure") and kolom_ada(df, "focus"):
            exp = _kolom_numerik(d, "exposure")
            foc = _kolom_numerik(d, "focus")
            d["_exp_c"] = exp - np.nanmean(exp)
            d["_foc_c"] = foc - np.nanmean(foc)
            d["_exp_x_foc"] = d["_exp_c"] * d["_foc_c"]
            kd, r2d, nd, dbd = ols_terkontrol(
                d, y, ["_exp_c", "_foc_c", "_exp_x_foc"],
                ["saturation", "contrast", "brightness"])
            tulis_model("(d) bias ~ exposure + focus + exposure*focus "
                        "(interaksi) + kontrol + dummy lubang",
                        kd, r2d, nd, dbd, sorot="_exp_x_foc")
            if kd is not None:
                inter = kd.get("_exp_x_foc")
                lap.append("    BACAAN EKSPLORATIF: koefisien interaksi "
                           "exposure*focus = %s. Bila jauh dari nol, efek "
                           "exposure terhadap bias BERGANTUNG pada focus "
                           "(dan sebaliknya); bila dekat nol, tidak ada "
                           "bukti interaksi. Ini BUKAN bukti kausal."
                           % fmt(inter))
                # Pembanding tanpa interaksi, supaya kenaikan R^2 terlihat.
                kd0, r2d0, nd0, dbd0 = ols_terkontrol(
                    d, y, ["_exp_c", "_foc_c"], ["saturation", "contrast",
                                                 "brightness"])
                if kd0 is not None:
                    lap.append("    Pembanding tanpa interaksi: R^2=%s "
                               "(n=%d); dengan interaksi: R^2=%s. Selisih "
                               "R^2 = %s."
                               % (fmt(r2d0), nd0, fmt(r2d),
                                  fmt(r2d - r2d0) if r2d is not None
                                  and r2d0 is not None else "-"))
        else:
            lap.append("(d) dilewati: kolom exposure/focus tidak ada.")
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi mediasi tidak bisa dihitung: %s" % e)
    lap.append("")


# ---------------------------------------------------------------- seksi 5
def cerita_lubang(sub, err_col):
    """Satu baris cerita awam untuk satu lubang."""
    mean_err = sub["_err"].mean()
    sd = sub["_err"].std(ddof=1)
    lolos_rate = sub["_lolos"].mean() if "_lolos" in sub else float("nan")
    gt = sub["_gt"].iloc[0] if "_gt" in sub and len(sub) else float("nan")
    tol = toleransi_mm(gt)
    arah = "over (ukur lebih besar)" if mean_err > 0 else "under (ukur lebih kecil)"
    if abs(mean_err) <= tol:
        kata = "rata-rata masih dalam toleransi"
    else:
        kata = "rata-rata DI LUAR toleransi"
    return ("%s: %s ~%s%.3f mm (SD %.3f), lolos %.0f%%, %s "
            "(toleransi +-%.2f mm)."
            % (sub["hole_id"].iloc[0], arah, "+" if mean_err >= 0 else "",
               mean_err, sd if pd.notna(sd) else 0.0,
               100 * lolos_rate if pd.notna(lolos_rate) else 0.0,
               kata, tol if pd.notna(tol) else 0.0))


def seksi_per_lubang(df, err_col, lap):
    """Cerita per lubang. Mengembalikan DataFrame (untuk per_hole_story.csv)."""
    lap.append("5. CERITA PER LUBANG")
    lap.append("-" * 60)
    if err_col is None or not kolom_ada(df, "hole_id"):
        lap.append("Dilewati: kolom error utama / hole_id tidak ada.")
        lap.append("")
        return None
    try:
        baris = []
        for hid, sub in df.groupby("hole_id"):
            sub_ok = sub.dropna(subset=["_err"])
            if len(sub_ok) == 0:
                baris.append({"hole_id": hid, "mean_err_mm": np.nan,
                              "sd_mm": np.nan, "pass_rate": np.nan,
                              "best_exposure": None, "best_focus": None,
                              "best_saturation": None, "best_contrast": None,
                              "worst_exposure": None, "worst_focus": None,
                              "worst_saturation": None, "worst_contrast": None,
                              "cerita": "%s: tidak ada pengukuran yang berhasil."
                                        % hid})
                continue
            i_best = sub_ok["_abs_err"].idxmin()
            i_worst = sub_ok["_abs_err"].idxmax()
            rec = {"hole_id": hid,
                   "mean_err_mm": float(sub_ok["_err"].mean()),
                   "sd_mm": float(sub_ok["_err"].std(ddof=1))
                   if len(sub_ok) > 1 else 0.0,
                   "pass_rate": float(sub_ok["_lolos"].mean()),
                   "cerita": cerita_lubang(sub_ok, err_col)}
            for pref, idx in (("best", i_best), ("worst", i_worst)):
                for p in CAMERA_PARAMS:
                    rec["%s_%s" % (pref, p)] = (
                        sub.loc[idx, p] if kolom_ada(df, p) else None)
            baris.append(rec)
        story = pd.DataFrame(baris).sort_values("hole_id")
        for _, r in story.iterrows():
            lap.append("%s  mean=%s mm  SD=%s  lolos=%.0f%%" % (
                r["hole_id"], fmt(r["mean_err_mm"]), fmt(r["sd_mm"]),
                100 * r["pass_rate"] if pd.notna(r["pass_rate"]) else 0.0))
            best_txt = ", ".join("%s=%s" % (p, r["best_%s" % p])
                                 for p in CAMERA_PARAMS
                                 if pd.notna(r["best_%s" % p]))
            worst_txt = ", ".join("%s=%s" % (p, r["worst_%s" % p])
                                  for p in CAMERA_PARAMS
                                  if pd.notna(r["worst_%s" % p]))
            lap.append("    terbaik di: %s" % (best_txt or "-"))
            lap.append("    terburuk di: %s" % (worst_txt or "-"))
            lap.append("    %s" % r["cerita"])
        lap.append("")
        return story
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi per lubang tidak bisa dihitung: %s" % e)
        lap.append("")
        return None


# ---------------------------------------------------------------- seksi 6
def seksi_per_setting(df, err_col, lap):
    """Metrik final per kombinasi setting. Mengembalikan DataFrame."""
    lap.append("6. METRIK FINAL PER KOMBINASI SETTING")
    lap.append("-" * 60)
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return None
    try:
        kunci = [p for p in CAMERA_PARAMS if kolom_ada(df, p)]
        if not kunci:
            lap.append("Dilewati: tidak ada kolom setting kamera di CSV.")
            lap.append("")
            return None
        d = df.dropna(subset=["_err"])
        if len(d) == 0:
            lap.append("Dilewati: tidak ada baris dengan error utama.")
            lap.append("")
            return None
        g = d.groupby(kunci)
        met = g.agg(mae=("_abs_err", "mean"),
                    bias=("_err", "mean"),
                    sd=("_err", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
                    maxae=("_abs_err", "max"),
                    pass_count=("_lolos", "sum"),
                    n_holes=("_err", "size")).reset_index()
        met = met.sort_values(["pass_count", "mae"],
                              ascending=[False, True]).reset_index(drop=True)
        lap.append("10 kombinasi terbaik (lolos terbanyak, lalu MAE terkecil):")
        lap.append("%-28s %7s %8s %7s %7s %6s %5s" % (
            "setting", "MAE", "BIAS", "SD", "MaxAE", "lolos", "n"))
        for _, r in met.head(10).iterrows():
            setting = ", ".join("%s=%s" % (p, r[p]) for p in kunci)
            lap.append("%-28s %7s %8s %7s %7s %6d %5d" % (
                setting[:28], fmt(r["mae"]), fmt(r["bias"]), fmt(r["sd"]),
                fmt(r["maxae"]), int(r["pass_count"]), int(r["n_holes"])))
        lap.append("Tabel lengkap ada di per_setting_metrics.csv "
                   "(%d kombinasi)." % len(met))
        lap.append("")
        return met
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi metrik per setting tidak bisa dihitung: %s" % e)
        lap.append("")
        return None


# ---------------------------------------------------------------- seksi 7
def seksi_metode(df, lap):
    lap.append("7. PERBANDINGAN METODE (singkat)")
    lap.append("-" * 60)
    try:
        def ringkas(prefix_list, label):
            lap.append("%s:" % label)
            lap.append("  %-22s %8s %8s %6s" % ("varian", "MAE", "bias", "n"))
            ada = False
            for pref in prefix_list:
                # Nama baru dulu; kalau CSV lama, baca kolom nama lama
                # ("ls" -> "kasa", "zernike" -> "zernike-approx") tapi
                # tampilkan tetap dengan nama baru.
                col = "err_%s_mm" % pref
                col_lama = None
                if not kolom_ada(df, col):
                    col_lama = ("err_%s_mm" % pref.replace("kasa", "ls")
                                .replace("zernike-approx", "zernike"))
                    if kolom_ada(df, col_lama):
                        col = col_lama
                    else:
                        continue
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(s) == 0:
                    continue
                ada = True
                lap.append("  %-22s %8s %8s %6d%s" % (
                    pref, fmt(s.abs().mean()), fmt(s.mean()), len(s),
                    "  (kolom nama lama)" if col_lama else ""))
            if not ada:
                lap.append("  (tidak ada varian yang tersedia di CSV)")
        ringkas(["%s_otsu_wplat" % f for f in FITS],
                "Per metode fitting (edge Otsu, kalibrasi wplat)")
        ringkas(["mic_%s_wplat" % e for e in EDGES],
                "Per metode tepi (fitting MIC, kalibrasi wplat)")
        ringkas(["mic_otsu_%s" % c for c in CALIBS],
                "Per kalibrasi (fitting MIC, edge Otsu)")
        lap.append("MAE = rata-rata |error|; bias = rata-rata error "
                   "(+ = ukur lebih besar dari GT VMS).")
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi perbandingan metode tidak bisa dihitung: %s" % e)
    lap.append("")


# ---------------------------------------------------------------- seksi 8
def seksi_per_resolusi(df, err_col, lap, kolom_resolusi_tidak_ada=False):
    """Metrik final per resolusi + cek interaksi resolusi x exposure/focus.

    Resolusi diperlakukan sebagai FAKTOR (Eril 5 Des 2026): tabel MAE,
    bias, SD, MaxAE, dan jumlah lolos per resolusi, plus cek interaksi —
    apakah efek exposure (atau focus) terhadap bias BERGANTUNG pada
    resolusi. Cek interaksi ini EKSPLORATIF (bukan bukti kausal), sama
    seperti seksi mediasi: model OLS dengan kontrol + dummy lubang, dan
    kenaikan R^2 saat suku interaksi masuk yang dilaporkan.

    Syarat cek interaksi: minimal 2 resolusi DAN minimal 2 level variabel
    pasangannya (exposure dulu; kalau exposure konstan, coba focus).
    Bila syarat tidak terpenuhi — termasuk bila hanya satu resolusi di
    data — seksi perbandingan dilewati dengan CATATAN yang jelas, bukan
    crash. Tabel per resolusi sendiri tetap ditulis walau satu resolusi.

    Mengembalikan DataFrame metrik per resolusi (untuk
    per_resolution_metrics.csv) atau None.
    """
    lap.append("8. PER RESOLUSI (resolusi sebagai faktor)")
    lap.append("-" * 60)
    if kolom_resolusi_tidak_ada:
        lap.append("CATATAN: CSV input TIDAK punya kolom resolution (CSV lama) "
                   "— semua baris dianggap 4K (lihat siapkan_resolusi).")
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return None
    try:
        d = df.dropna(subset=["_err"]).copy()
        if len(d) == 0:
            lap.append("Dilewati: tidak ada baris dengan error utama.")
            lap.append("")
            return None
        foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
        g = d.groupby("resolution")
        met = g.agg(mae=("_abs_err", "mean"),
                    bias=("_err", "mean"),
                    sd=("_err", lambda s: s.std(ddof=1) if len(s) > 1 else 0.0),
                    maxae=("_abs_err", "max"),
                    pass_count=("_lolos", "sum"),
                    n_holes=("_err", "size")).reset_index()
        if foto_col:
            n_foto = (d.groupby("resolution")[foto_col].nunique()
                      .rename("n_foto"))
            met = met.merge(n_foto, on="resolution", how="left")
        else:
            met["n_foto"] = np.nan
        met["pass_rate"] = met["pass_count"] / met["n_holes"]
        # Urutkan dari MAE terkecil (paling akurat) ke terbesar.
        met = met.sort_values("mae").reset_index(drop=True)
        lap.append("%-10s %7s %8s %7s %7s %6s %6s %7s" % (
            "resolusi", "MAE", "BIAS", "SD", "MaxAE", "lolos", "n", "n foto"))
        for _, r in met.iterrows():
            lap.append("%-10s %7s %8s %7s %7s %6d %6d %7s" % (
                r["resolution"], fmt(r["mae"]), fmt(r["bias"]), fmt(r["sd"]),
                fmt(r["maxae"]), int(r["pass_count"]), int(r["n_holes"]),
                int(r["n_foto"]) if pd.notna(r["n_foto"]) else "-"))
        lap.append("Lolos = |error| <= toleransi (GT<5: 0,05; 5-10: 0,10; "
                   ">10: 0,20 mm). Tabel lengkap ada di "
                   "per_resolution_metrics.csv.")
        if len(met) >= 2:
            terbaik = met.iloc[0]
            lap.append("Resolusi dengan MAE terkecil: %s (MAE %s mm, lolos "
                       "%d/%d)." % (terbaik["resolution"], fmt(terbaik["mae"]),
                                    int(terbaik["pass_count"]),
                                    int(terbaik["n_holes"])))
        lap.append("")

        # --- cek interaksi resolusi x exposure (atau x focus) ----------
        lap.append("Cek interaksi resolusi x exposure/focus "
                   "(EKSPLORATIF — bukan bukti kausal):")
        n_res = d["resolution"].nunique()
        if n_res < 2:
            lap.append("  DILEWATI: hanya ada %d resolusi di data (%s). "
                       "Perbandingan antar resolusi dan cek interaksi butuh "
                       "minimal 2 resolusi."
                       % (n_res, ", ".join(sorted(
                           d["resolution"].astype(str).unique()))))
            lap.append("")
            return met
        # Variabel pasangan: exposure dulu; kalau konstan, coba focus.
        pasangan = None
        for kandidat in ("exposure", "focus"):
            if kolom_ada(d, kandidat):
                unik = pd.to_numeric(d[kandidat], errors="coerce").dropna().unique()
                if len(unik) >= 2:
                    pasangan = kandidat
                    break
        if pasangan is None:
            lap.append("  DILEWATI: exposure dan focus sama-sama konstan "
                       "atau tidak ada di data — interaksi tidak bisa diuji "
                       "(butuh minimal 2 level exposure atau focus).")
            lap.append("")
            return met
        # Model OLS baris-per-lubang dengan dummy lubang (seperti seksi 4):
        # (A) bias ~ pasangan + resolusi_ordinal + kontrol + dummy lubang
        # (B) bias ~ pasangan + resolusi_ordinal + pasangan*resolusi
        #     + kontrol + dummy lubang. Kenaikan R^2 dan koefisien
        #     interaksi dilaporkan; ini EKSPLORATIF, bukan bukti kausal.
        d["_res_c"] = (pd.to_numeric(d["resolusi_ordinal"], errors="coerce")
                       - np.nanmean(pd.to_numeric(
                           d["resolusi_ordinal"], errors="coerce")))
        d["_pas_c"] = (pd.to_numeric(d[pasangan], errors="coerce")
                       - np.nanmean(pd.to_numeric(d[pasangan],
                                                  errors="coerce")))
        d["_res_x_pas"] = d["_res_c"] * d["_pas_c"]
        kontrol = [p for p in ("focus", "saturation", "contrast", "brightness")
                   if p != pasangan and kolom_ada(d, p)]
        y = d["_err"].to_numpy(dtype=float)
        ka, r2a, na, dba = ols_terkontrol(d, y, ["_pas_c", "_res_c"], kontrol)
        if ka is None:
            lap.append("  Model dasar (tanpa interaksi) tidak bisa dihitung "
                       "(n=%d, data tidak cukup); cek interaksi dilewati." % na)
            lap.append("")
            return met
        lap.append("  (A) bias ~ %s + resolusi + kontrol + dummy lubang "
                   "(n=%d, R^2=%s)" % (pasangan, na, fmt(r2a)))
        kb, r2b, nb, dbb = ols_terkontrol(
            d, y, ["_pas_c", "_res_c", "_res_x_pas"], kontrol)
        if kb is None:
            lap.append("  Model dengan interaksi tidak bisa dihitung; "
                       "cek interaksi dilewati.")
            lap.append("")
            return met
        lap.append("  (B) bias ~ %s + resolusi + %s*resolusi (interaksi) "
                   "+ kontrol + dummy lubang (n=%d, R^2=%s)"
                   % (pasangan, pasangan, nb, fmt(r2b)))
        inter = kb.get("_res_x_pas")
        lap.append("  Koefisien interaksi %s*resolusi = %s; selisih R^2 "
                   "(B - A) = %s." % (pasangan, fmt(inter),
                                      fmt(r2b - r2a) if r2a is not None
                                      and r2b is not None else "-"))
        # "Bukan nol" yang berarti: koefisien >= 0,01 mm DAN R^2 naik
        # >= 0,01 — kalau tidak, interaksinya praktis nol (dulu ambang
        # 1e-9 terlalu ketat: koefisien 0,002 dengan dR^2 0,001 ikut
        # terbaca "konsisten dengan interaksi", padahal tidak berarti).
        dr2 = (r2b - r2a) if r2a is not None and r2b is not None else 0.0
        if inter is not None and abs(inter) >= 0.01 and dr2 >= 0.01:
            lap.append("  BACAAN EKSPLORATIF: koefisien interaksi bukan nol — "
                       "pola ini KONSISTEN DENGAN efek %s terhadap bias "
                       "BERGANTUNG pada resolusi (efeknya beda di resolusi "
                       "rendah vs tinggi). Ini BUKAN bukti kausal."
                       % pasangan)
        else:
            lap.append("  BACAAN EKSPLORATIF: koefisien interaksi dekat nol — "
                       "tidak ada bukti efek %s terhadap bias bergantung "
                       "pada resolusi. Ini BUKAN bukti kausal." % pasangan)
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi per resolusi tidak bisa dihitung: %s" % e)
        return None
    lap.append("")
    return met


# ---------------------------------------------------------------- seksi 9
def seksi_rantai_brightness(df, err_col, lap):
    """9. RANTAI BRIGHTNESS -> INTENSITAS PIXEL -> FOCUS -> TEPI -> ERROR.

    Tujuan Eril (5 Des 2026, sweep v2): melihat hubungan kecerahan lampu
    (PWM 0-255 via Arduino) dengan intensitas pixel (gray_crop,
    gray_frame), focus terbaik di tiap level PWM, metrik tepi
    (esf_width_px, edge_contrast, plateau), sampai ke error diameter.
    Semua dihitung LEVEL FOTO (satu baris per foto; 11 lubang per foto
    dirata-rata dulu, bukan dihitung sebagai 11 tangkapan independen).

    Yang ditampilkan per level PWM: jumlah foto, gray_crop (rata-rata +
    rentang min-maks), gray_frame rata-rata, focus terbaik (focus dengan
    MAE rata-rata terkecil di level itu), metrik tepi rata-rata, bias
    rata-rata, MAE, dan lolos per foto (dari 11). Ditambah korelasi
    rantai: brightness vs gray_crop, brightness vs gray_frame, dan
    gray_crop vs |bias| — semuanya level foto, semuanya BEBAS GT
    (brightness dan metrik citra bukan turunan GT).

    Mengembalikan DataFrame metrik per level brightness (untuk
    per_brightness_metrics.csv) atau None. Bila CSV input tidak punya
    kolom brightness (CSV v1), seksi ini dilewati dengan catatan, bukan
    crash.
    """
    lap.append("9. RANTAI BRIGHTNESS -> INTENSITAS PIXEL -> FOCUS -> TEPI -> ERROR")
    lap.append("-" * 60)
    if err_col is None:
        lap.append("Dilewati: kolom error utama tidak ada.")
        lap.append("")
        return None
    if not kolom_ada(df, "brightness"):
        lap.append("Dilewati: kolom brightness tidak ada di CSV (CSV lama v1, "
                   "sebelum dimensi brightness PWM ditambahkan di sweep v2).")
        lap.append("")
        return None
    try:
        d = df.dropna(subset=["_err"]).copy()
        if len(d) == 0:
            lap.append("Dilewati: tidak ada baris dengan error utama.")
            lap.append("")
            return None
        foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
        # --- agregasi level foto: satu baris per foto -------------------
        agg_cols = ["_err", "_abs_err", "brightness", "focus", "exposure",
                    "gray_crop", "gray_frame", "esf_width_px",
                    "edge_contrast", "plateau"]
        agg_cols = [c for c in agg_cols if kolom_ada(d, c)]
        if foto_col:
            df_foto = d.groupby(foto_col)[agg_cols].mean().reset_index()
            lolos_foto = d.groupby(foto_col)["_lolos"].sum().rename("lolos_foto")
            df_foto = df_foto.merge(lolos_foto, on=foto_col, how="left")
            lap.append("Dihitung LEVEL FOTO: %d foto." % len(df_foto))
        else:
            df_foto = d.copy()
            df_foto["lolos_foto"] = df_foto["_lolos"]
            lap.append("CATATAN: kolom photo_file tidak ada, agregasi per foto "
                       "tidak bisa dilakukan; rantai memakai baris apa adanya.")
        # --- korelasi rantai (level foto, BEBAS GT) ----------------------
        lap.append("Korelasi rantai (Pearson r, level foto):")
        for col_x, col_y, nama in (
                ("brightness", "gray_crop", "brightness vs gray_crop"),
                ("brightness", "gray_frame", "brightness vs gray_frame"),
                ("gray_crop", "_abs_err", "gray_crop vs |bias|")):
            if not (kolom_ada(df_foto, col_x) and kolom_ada(df_foto, col_y)):
                lap.append("  %-28s dilewati: kolom %s/%s tidak ada"
                           % (nama, col_x, col_y))
                continue
            r, n = pearson_r(pd.to_numeric(df_foto[col_x], errors="coerce"),
                             pd.to_numeric(df_foto[col_y], errors="coerce"))
            lap.append("  %-28s r=%s (n=%d)"
                       % (nama, fmt(r, 2) if r is not None else "-", int(n)))
        lap.append("")

        # --- focus terbaik per level PWM (MAE rata-rata terkecil) --------
        if not (kolom_ada(df_foto, "focus") and kolom_ada(df_foto, "brightness")):
            lap.append("Dilewati: kolom focus/brightness tidak ada.")
            lap.append("")
            return None
        per_foc = (df_foto.groupby(["brightness", "focus"])
                   .agg(mae=("_abs_err", "mean"),
                        n_foto=("_abs_err", "size")).reset_index())
        idx_best = per_foc.groupby("brightness")["mae"].idxmin()
        best_focus = per_foc.loc[idx_best].set_index("brightness")

        # --- tabel per level PWM ------------------------------------------
        g = df_foto.groupby("brightness")
        met = g.agg(n_foto=("_abs_err", "size"),
                    gray_crop_mean=("gray_crop", "mean"),
                    gray_crop_min=("gray_crop", "min"),
                    gray_crop_max=("gray_crop", "max"),
                    gray_frame_mean=("gray_frame", "mean"),
                    esf_width_px_mean=("esf_width_px", "mean"),
                    edge_contrast_mean=("edge_contrast", "mean"),
                    plateau_mean=("plateau", "mean"),
                    bias_mean=("_err", "mean"),
                    mae=("_abs_err", "mean"),
                    lolos_per_foto=("lolos_foto", "mean")).reset_index()
        # Kolom metrik citra boleh tidak ada di CSV (mis. CSV lama tanpa
        # metrik tepi): isi NaN supaya tabel tetap jalan.
        for c in ("gray_crop_mean", "gray_crop_min", "gray_crop_max",
                  "gray_frame_mean", "esf_width_px_mean",
                  "edge_contrast_mean", "plateau_mean"):
            if c not in met.columns:
                met[c] = np.nan
        met["pass_rate"] = met["lolos_per_foto"] / 11.0
        met["best_focus"] = met["brightness"].map(best_focus["focus"])
        met["best_focus_mae"] = met["brightness"].map(best_focus["mae"])
        met = met.sort_values("brightness").reset_index(drop=True)
        lap.append("%-11s %6s %11s %11s %10s %10s %10s %10s %8s %7s %11s %10s" % (
            "brightness", "n foto", "gray_crop", "gray_crop", "gray_frame",
            "focus", "esf_width", "edge_contr", "plateau", "bias", "MAE",
            "lolos/foto"))
        lap.append("%-11s %6s %11s %11s %10s %10s %10s %10s %8s %7s %11s %10s" % (
            "(PWM)", "", "rata-rata", "rentang", "rata-rata", "terbaik",
            "rata-rata", "rata-rata", "rata-rata", "rata-rata", "", "(dari 11)"))
        for _, r in met.iterrows():
            lap.append("%-11s %6d %11s %11s %10s %10s %10s %10s %8s %7s %11s %10s" % (
                r["brightness"], int(r["n_foto"]),
                fmt(r["gray_crop_mean"], 1),
                ("%s-%s" % (fmt(r["gray_crop_min"], 1),
                            fmt(r["gray_crop_max"], 1))
                 if pd.notna(r["gray_crop_min"]) else "-"),
                fmt(r["gray_frame_mean"], 1),
                (fmt(r["best_focus"], 0)
                 if pd.notna(r["best_focus"]) else "-"),
                fmt(r["esf_width_px_mean"], 2),
                fmt(r["edge_contrast_mean"], 1),
                fmt(r["plateau_mean"], 1),
                fmt(r["bias_mean"]),
                fmt(r["mae"]),
                fmt(r["lolos_per_foto"], 1)))
        lap.append("gray_crop rentang = min-maks gray_crop per level PWM; "
                   "focus terbaik = focus dengan MAE rata-rata terkecil di "
                   "level itu; lolos/foto = rata-rata jumlah lubang lolos "
                   "per foto (dari 11). Tabel lengkap ada di "
                   "per_brightness_metrics.csv.")
        lap.append("")
        return met
    except Exception as e:  # noqa: BLE001
        lap.append("Seksi rantai brightness tidak bisa dihitung: %s" % e)
        lap.append("")
        return None


# ------------------------------------------------- lampiran: diagnostik scoring
def seksi_diagnostik_scoring(df, lap, penanda_nama_lama=None):
    """LAMPIRAN — diagnostik scoring (BUKAN prediktor).

    esf_shift_vs_gt_px / esf_shift_vs_gt_mm MENGANDUNG GT (geser tepi
    lawan GT VMS), jadi hanya dilaporkan di sini sebagai diagnostik
    scoring — tidak pernah dipakai sebagai prediktor di korelasi atau
    regresi mana pun. Kalau kolomnya tidak ada, lampiran ini dilewati
    dengan catatan, bukan crash.
    """
    lap.append("LAMPIRAN: DIAGNOSTIK SCORING (mengandung GT — BUKAN prediktor)")
    lap.append("-" * 60)
    lap.append("esf_shift_vs_gt_mm = geser tepi (r50) lawan GT VMS, dalam mm. "
               "Ini DIAGNOSTIK SCORING saja: hanya untuk menilai seberapa "
               "jauh tepi bergeser dari GT, dan TIDAK PERNAH dipakai sebagai "
               "prediktor di korelasi/regresi (lihat seksi 2 dan 4).")
    if penanda_nama_lama and any("esf_shift" in p for p in penanda_nama_lama):
        lap.append("CATATAN: input memakai penamaan lama (esf_shift_mm / "
                   "esf_shift_px); nilainya dibaca sebagai "
                   "esf_shift_vs_gt_mm / esf_shift_vs_gt_px.")
    try:
        if not kolom_ada(df, "esf_shift_vs_gt_mm"):
            lap.append("Dilewati: kolom esf_shift_vs_gt_mm tidak ada di CSV.")
            lap.append("")
            return
        s = pd.to_numeric(df["esf_shift_vs_gt_mm"], errors="coerce").dropna()
        if len(s) == 0:
            lap.append("Dilewati: kolom esf_shift_vs_gt_mm kosong.")
            lap.append("")
            return
        lap.append("Keseluruhan: rata-rata %s mm, SD %s mm, min %s mm, "
                   "maks %s mm (n=%d)"
                   % (fmt(s.mean()), fmt(s.std(ddof=1)) if len(s) > 1 else "0",
                      fmt(s.min()), fmt(s.max()), len(s)))
        if kolom_ada(df, "esf_shift_vs_gt_px"):
            sp = pd.to_numeric(df["esf_shift_vs_gt_px"],
                               errors="coerce").dropna()
            if len(sp):
                lap.append("Dalam piksel: rata-rata %s px, SD %s px (n=%d)"
                           % (fmt(sp.mean(), 2),
                              fmt(sp.std(ddof=1), 2) if len(sp) > 1 else "0",
                              len(sp)))
        if kolom_ada(df, "hole_id"):
            lap.append("Per lubang (rata-rata esf_shift_vs_gt_mm):")
            for hid, sub in df.groupby("hole_id"):
                ss = pd.to_numeric(sub["esf_shift_vs_gt_mm"],
                                   errors="coerce").dropna()
                if len(ss):
                    lap.append("  %s: %s mm (n=%d)"
                               % (hid, fmt(ss.mean()), len(ss)))
    except Exception as e:  # noqa: BLE001
        lap.append("Lampiran diagnostik scoring tidak bisa dihitung: %s" % e)
    lap.append("")


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Analisis CSV pengukuran EDA menjadi laporan teks + CSV ringkasan.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=ALL_IN_EPILOG)
    ap.add_argument("input", nargs="?", default=None,
                    help="CSV hasil measure_eda.py (posisi pertama); bila "
                         "tidak diisi, pakai file default mode ALL-IN "
                         "(lihat epilog --help)")
    ap.add_argument("--input", dest="input_opt", default=None,
                    help="CSV hasil measure_eda.py")
    ap.add_argument("--out-dir", default=None,
                    help="Folder keluaran (default: <folder input>/"
                         "eda_report_<nama-file-csv>, unik per input "
                         "supaya tidak menimpa report sebelumnya)")
    ap.add_argument("--primary", default="mic_otsu_wplat",
                    help="Prefix varian utama, default mic_otsu_wplat "
                         "(dipakai kolom err_<primary>_mm)")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows (toast + bunyi looping) saat "
                         "script selesai atau dibatalkan; matikan lewat "
                         "tombol di notifikasi")
    args = ap.parse_args(argv)
    def _alarm(title, msg):
        if args.alarm and send_alarm is not None:
            send_alarm(title, msg)

    # Mode ALL-IN: tanpa argumen, resolve file CSV default berurutan.
    in_path = args.input_opt or args.input or resolve_default_input()
    if not in_path:
        print("ERROR: tidak ada file CSV input default yang ditemukan.",
              file=sys.stderr)
        print("Path yang dicoba (berurutan):", file=sys.stderr)
        for cand in default_input_candidates():
            print(f"  - {cand}", file=sys.stderr)
        print("Jalankan dengan file CSV sebagai argumen, contoh:",
              file=sys.stderr)
        print("  python analyze_eda.py eda_measurements.csv", file=sys.stderr)
        _alarm("Analisis EDA dibatalkan", "Tidak ada file CSV input.")
        return 2
    if args.input_opt is None and args.input is None:
        print(f"Mode ALL-IN: file input default dipakai: {in_path}",
              flush=True)
    if not os.path.isfile(in_path):
        print("ERROR: file input tidak ditemukan: %s" % in_path, file=sys.stderr)
        _alarm("Analisis EDA dibatalkan", "File CSV input tidak ditemukan.")
        return 2

    # Default out-dir: folder unik per file input (pakai nama file CSV-nya),
    # supaya report tidak saling menimpa. Sebelumnya default-nya selalu
    # "eda_report" di folder yang sama — tiap run menimpa report sebelumnya
    # (Eril kena timpa berkali-kali). --out-dir eksplisit tetap menang.
    if args.out_dir:
        out_dir = args.out_dir
    else:
        _stem = os.path.splitext(os.path.basename(in_path))[0]
        out_dir = os.path.join(os.path.dirname(os.path.abspath(in_path)),
                               "eda_report_" + _stem)
    os.makedirs(out_dir, exist_ok=True)

    try:
        df = pd.read_csv(in_path)
    except Exception as e:  # noqa: BLE001
        print("ERROR: gagal membaca CSV: %s" % e, file=sys.stderr)
        _alarm("Analisis EDA dibatalkan", "Gagal membaca CSV.")
        return 2
    if len(df) == 0:
        print("ERROR: CSV kosong.", file=sys.stderr)
        _alarm("Analisis EDA dibatalkan", "CSV kosong.")
        return 2

    df, err_col, _d_col, penanda_nama_lama = siapkan_df(df, args.primary)
    # Resolusi sebagai faktor: normalisasi kolom resolution (CSV lama
    # tanpa kolom -> 4K) + tambah resolusi_ordinal (BEBAS GT).
    df, kolom_resolusi_tidak_ada = siapkan_resolusi(df)

    lap = []
    lap.append("LAPORAN ANALISIS EDA — PENGUKURAN DIAMETER LUBANG")
    lap.append("=" * 60)
    lap.append("Input        : %s" % os.path.abspath(in_path))
    lap.append("Varian utama : %s (kolom err_%s_mm)" % (args.primary, args.primary))
    lap.append("GT           : VMS (SmartScope VMS-2515G, PT XYZ) — "
               "hanya untuk scoring, tidak untuk koreksi")
    lap.append("ATURAN GT (mengikat): GT VMS HANYA untuk scoring (error, MAE, "
               "bias, SD, MaxAE, pass rate) SETELAH pengukuran selesai. GT "
               "tidak mempengaruhi penerimaan foto, identifikasi lubang, "
               "penghentian sweep, pemilihan subset, atau variabel prediktor "
               "apa pun. Tidak ada scale2, scale3, atau koreksi yang difit "
               "ke GT dengan nama apa pun.")
    if penanda_nama_lama:
        lap.append("Penamaan lama di input: %s" % ", ".join(penanda_nama_lama))
    lap.append("Toleransi    : GT<5 mm -> +-0,05; 5-10 mm -> +-0,10; "
               ">10 mm -> +-0,20")
    lap.append("")

    seksi_overview(df, err_col, lap)
    kor = seksi_korelasi(df, err_col, lap, penanda_nama_lama)
    seksi_dua_arah(df, err_col, lap)
    seksi_mediasi(df, err_col, lap)
    story = seksi_per_lubang(df, err_col, lap)
    met = seksi_per_setting(df, err_col, lap)
    seksi_metode(df, lap)
    met_res = seksi_per_resolusi(df, err_col, lap, kolom_resolusi_tidak_ada)
    met_bri = seksi_rantai_brightness(df, err_col, lap)
    seksi_diagnostik_scoring(df, lap, penanda_nama_lama)

    # --- tulis keluaran -------------------------------------------------
    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lap) + "\n")

    if kor is not None:
        kor.to_csv(os.path.join(out_dir, "correlations.csv"), index=False)
    else:
        pd.DataFrame(columns=["variabel", "target", "level", "r", "n",
                              "bacaan"]).to_csv(
            os.path.join(out_dir, "correlations.csv"), index=False)
    if story is not None:
        story.to_csv(os.path.join(out_dir, "per_hole_story.csv"), index=False)
    else:
        pd.DataFrame(columns=["hole_id", "mean_err_mm", "sd_mm", "pass_rate",
                              "cerita"]).to_csv(
            os.path.join(out_dir, "per_hole_story.csv"), index=False)
    if met is not None:
        met.to_csv(os.path.join(out_dir, "per_setting_metrics.csv"), index=False)
    else:
        pd.DataFrame(columns=["mae", "bias", "sd", "maxae", "pass_count",
                              "n_holes"]).to_csv(
            os.path.join(out_dir, "per_setting_metrics.csv"), index=False)
    if met_res is not None:
        met_res.to_csv(os.path.join(out_dir, "per_resolution_metrics.csv"),
                       index=False)
    else:
        pd.DataFrame(columns=["resolution", "mae", "bias", "sd", "maxae",
                              "pass_count", "n_holes", "n_foto",
                              "pass_rate"]).to_csv(
            os.path.join(out_dir, "per_resolution_metrics.csv"), index=False)
    if met_bri is not None:
        met_bri.to_csv(os.path.join(out_dir, "per_brightness_metrics.csv"),
                       index=False)
    else:
        pd.DataFrame(columns=["brightness", "n_foto", "gray_crop_mean",
                              "gray_crop_min", "gray_crop_max",
                              "gray_frame_mean", "esf_width_px_mean",
                              "edge_contrast_mean", "plateau_mean",
                              "bias_mean", "mae", "lolos_per_foto",
                              "pass_rate", "best_focus",
                              "best_focus_mae"]).to_csv(
            os.path.join(out_dir, "per_brightness_metrics.csv"), index=False)

    # --- ringkasan konsol ----------------------------------------------
    foto_col = "photo_file" if kolom_ada(df, "photo_file") else None
    n_foto = df[foto_col].nunique() if foto_col else len(df)
    print("Selesai. n foto=%d, n baris=%d" % (n_foto, len(df)))
    if met is not None and len(met):
        b = met.iloc[0]
        kunci = [p for p in CAMERA_PARAMS if kolom_ada(df, p)]
        setting = ", ".join("%s=%s" % (p, b[p]) for p in kunci)
        print("Kombinasi terbaik: %s (lolos %d/%d, MAE %.3f mm)"
              % (setting, int(b["pass_count"]), int(b["n_holes"]),
                 float(b["mae"])))
    if kor is not None and len(kor):
        k2 = kor.dropna(subset=["r"]).copy()
        if len(k2):
            k2["absr"] = k2["r"].abs()
            top = k2.sort_values("absr", ascending=False).iloc[0]
            print("Korelasi terkuat: %s vs %s r=%+.2f (n=%d)"
                  % (top["variabel"], top["target"], float(top["r"]),
                     int(top["n"])))
    print("Laporan: %s" % report_path)
    print("CSV: per_setting_metrics.csv, per_hole_story.csv, correlations.csv, "
          "per_resolution_metrics.csv, per_brightness_metrics.csv di %s" % out_dir)
    _alarm("Analisis EDA selesai",
           "Foto: %d | baris: %d | laporan tersimpan." % (n_foto, len(df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
