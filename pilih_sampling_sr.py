"""Pilih sampling SR: 300 foto BEST + 300 foto BAD dari sweep v2 (7.701 foto).

Aturan (perintah Eril 6 Des 2026, 12:20 WIB):
1. 300 best + 300 bad, 100 per resolusi (4K, 1080, 720). 2K DITINGGAL.
2. Bad: exposure e-6 s/d e-1 saja (yang SANGAT gelap e-7/e-8/e-9 + gagal
   deteksi langsung di-skip — tidak masuk sampling).
3. Tujuan: lihat apakah SR memperbaiki — bahkan di foto yg sudah 11/11,
   apakah masih lebih baik; dan di foto bad, apakah ada yg membaik atau
   tetap buruk.
4. Best vs Bad TIDAK BOLEH ketemu di setting yang sama (r1/r2): satu
   setting (res+focus+exp+bright) cuma boleh muncul SATU KALI di seluruh
   sampling. Kalau kedua repeat-nya bad, ambil SATU saja — yg lebih buruk.
5. SATU file ini yg filtering + meng-copy foto ke folder baru.

Baseline: RANSAC (CSV eda_measurements_ransac_v2_7k.csv).
- Best: lolos RANSAC tertinggi (11/11 dulu), lalu MAE terkecil.
- Bad: lolos RANSAC terendah (0/11 dulu), lalu MAE terbesar.

Pakai:
  python pilih_sampling_sr.py --csv eda_measurements_ransac_v2_7k.csv ^
      --src D:\\captures --out D:\\captures_sr_sample
  python pilih_sampling_sr.py --csv eda_measurements_ransac_v2_7k.csv ^
      --src D:\\captures --out D:\\captures_sr_sample --dry-run
      (cek hitungan dulu tanpa copy)

Hasil: out/best/*.png (300), out/bad/*.png (300),
out/manifest.csv (foto, kelas, resolusi, setting, lolos_ransac, mae_ransac).
"""
import argparse
import csv
import os
import re
import shutil
import sys

TOL = {"L01": 0.20, "L02": 0.20, "L03": 0.05, "L04": 0.10, "L05": 0.20,
       "L06": 0.10, "L07": 0.20, "L08": 0.20, "L09": 0.10, "L10": 0.10,
       "L11": 0.20}
RESOLUSI = ["4K", "1080", "720"]  # 2K ditinggal
PER_RES = 100
FNAME_RE = re.compile(r"_(4K|2K|1080|720)_f(\d+)_c\d+_s\d+_e(-?\d+)_b(\d+)_r(\d+)")


def parse_nama(pf):
    m = FNAME_RE.search(pf)
    if not m:
        return None
    return {"res": m.group(1), "focus": int(m.group(2)),
            "exp": int(m.group(3)), "bright": int(m.group(4)),
            "rep": int(m.group(5))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True,
                    help="CSV ukuran RANSAC v2 (eda_measurements_ransac_v2_7k.csv)")
    ap.add_argument("--src", required=True,
                    help="folder foto sweep (D:\\captures)")
    ap.add_argument("--out", required=True,
                    help="folder baru hasil sampling (D:\\captures_sr_sample)")
    ap.add_argument("--dry-run", action="store_true",
                    help="cek hitungan + tampilkan daftar, tanpa copy")
    args = ap.parse_args()

    # --- 1. hitung lolos + MAE RANSAC per foto ---
    per_foto = {}
    with open(args.csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pf = row.get("photo_file", "")
            lid = row.get("hole_id", "")
            if lid not in TOL:
                continue
            try:
                err = float(row.get("err_ransac_otsu_wplat_mm") or "")
            except (TypeError, ValueError):
                continue
            d = per_foto.setdefault(pf, {"lolos": 0, "abs_err": []})
            if abs(err) <= TOL[lid]:
                d["lolos"] += 1
            d["abs_err"].append(abs(err))
    foto = []
    for pf, d in per_foto.items():
        info = parse_nama(pf)
        if info is None:
            continue
        info["photo"] = pf
        info["lolos"] = d["lolos"]
        info["mae"] = sum(d["abs_err"]) / len(d["abs_err"])
        info["setting"] = (info["res"], info["focus"], info["exp"],
                           info["bright"])
        foto.append(info)
    print(f"foto di CSV: {len(foto)}")

    # --- 2. BEST: lolos tertinggi, MAE terkecil, 1 foto per setting ---
    best = {r: [] for r in RESOLUSI}
    used_setting = set()
    for res in RESOLUSI:
        pool = sorted([f for f in foto if f["res"] == res],
                      key=lambda f: (-f["lolos"], f["mae"]))
        for f in pool:
            if len(best[res]) >= PER_RES:
                break
            if f["setting"] in used_setting:
                continue
            used_setting.add(f["setting"])
            best[res].append(f)
    for res in RESOLUSI:
        n11 = sum(1 for f in best[res] if f["lolos"] == 11)
        print(f"BEST {res}: {len(best[res])} foto "
              f"(11/11: {n11}, 10/11: "
              f"{sum(1 for f in best[res] if f['lolos'] == 10)})")

    # --- 3. BAD: exp e-6..e-1, lolos terendah, MAE terbesar ---
    # setting yg sudah dipakai BEST tidak boleh masuk BAD.
    bad = {r: [] for r in RESOLUSI}
    for res in RESOLUSI:
        pool = sorted(
            [f for f in foto if f["res"] == res and -6 <= f["exp"] <= -1
             and f["setting"] not in used_setting],
            key=lambda f: (f["lolos"], -f["mae"]))
        for f in pool:
            if len(bad[res]) >= PER_RES:
                break
            if f["setting"] in used_setting:
                continue
            used_setting.add(f["setting"])
            bad[res].append(f)
    for res in RESOLUSI:
        n0 = sum(1 for f in bad[res] if f["lolos"] == 0)
        print(f"BAD  {res}: {len(bad[res])} foto "
              f"(0/11: {n0}, exp: "
              f"{sorted(set(f['exp'] for f in bad[res]))})")

    # --- 4. tulis manifest + copy ---
    os.makedirs(args.out, exist_ok=True)
    manifest = os.path.join(args.out, "manifest.csv")
    n_copy = n_hilang = 0
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "kelas", "res", "focus", "exp", "bright",
                    "rep", "lolos_ransac", "mae_ransac"])
        for kelas, pilihan in (("best", best), ("bad", bad)):
            for res in RESOLUSI:
                for f in pilihan[res]:
                    w.writerow([f["photo"], kelas, f["res"], f["focus"],
                                f["exp"], f["bright"], f["rep"],
                                f["lolos"], f"{f['mae']:.4f}"])
                    if args.dry_run:
                        continue
                    dst_dir = os.path.join(args.out, kelas)
                    os.makedirs(dst_dir, exist_ok=True)
                    src = os.path.join(args.src, f["photo"])
                    dst = os.path.join(dst_dir, f["photo"])
                    if os.path.isfile(src):
                        shutil.copy2(src, dst)
                        n_copy += 1
                    else:
                        print(f"  HILANG (tidak di-copy): {src}")
                        n_hilang += 1
    print(f"manifest: {manifest}")
    if args.dry_run:
        print("DRY-RUN: tidak ada file di-copy.")
    else:
        print(f"di-copy: {n_copy} foto, hilang: {n_hilang}")
        print(f"folder: {os.path.join(args.out, 'best')} (300), "
              f"{os.path.join(args.out, 'bad')} (300)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
