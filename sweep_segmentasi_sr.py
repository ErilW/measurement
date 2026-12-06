#!/usr/bin/env python3
"""sweep_segmentasi_sr.py — Driver sweep segmentasi + SR (6 Des 2026,
perintah Eril: "tambah aja" — uji semua metode tepi + parameter).

Satu perintah, nge-loop grid config segmentasi/tepi, nulis SATU CSV
gabungan format panjang (satu baris per foto/lubang/jenis-gambar/
config/fit). Foto yang sama dipakai semua config -> perbandingan
dalam-foto tetap apple-to-apple.

Cara kerja (biar "combo semuanya" tidak meledak):
  Fase A (sekali saja): run_batch config baseline (Otsu) dengan
    --model all + --save-sr-dir PNG — upscale EDSR/HAT/Real-ESRGAN
    sekali, simpan crop SR-nya, ukur baseline.
  Fase B (per config): run_measure_saved — ukur ulang dari crop SR
    tersimpan (TANPA upscale ulang, tanpa GPU, cepat) dengan
    edge/parameter config itu.
  Gabung: semua CSV per-config digabung jadi SATU CSV panjang.
  --resume: config yang semua fotonya sudah ada di CSV gabungan
    dilewati; sub-run juga pakai --resume pada CSV per-config-nya
    (aman dari crash di tengah jalan).

Grid (one-factor-at-a-time di sekitar baseline warisan):
  baseline Otsu (gaussian blur 5, close 5); blur 3/7; close 3/7;
  adaptive blockSize 51/101/151 (C=5) dan C 2/5/10 (block=101);
  clahe clipLimit 1.0/2.0/4.0; canny-steger baseline;
  canny-zernike baseline; bilateral baseline.
  Total 16 config x 5 jenis gambar (RAW/Bicubic/EDSR/HAT/Real-ESRGAN)
  x 3 fit (MIC/Kasa/RANSAC).

Contoh (di laptop Eril — folder sample 600 foto):
  python sweep_segmentasi_sr.py --input-dir D:\\captures_sr_sample --mm-px 0.11592
  python sweep_segmentasi_sr.py --input-dir D:\\captures_sr_sample --mm-px 0.11592 --sample 5
  python sweep_segmentasi_sr.py --input-dir D:\\captures_sr_sample --mm-px 0.11592 --resume
"""
import argparse
import csv
import os
import random
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ukur_satu_with_model as usm

MODEL_DISPLAY = {"raw": "RAW", "bicubic": "Bicubic", "edsr": "EDSR",
                 "hat": "HAT", "realesrgan": "Real-ESRGAN"}

COMBINED_COLUMNS = ["photo", "hole", "image_type", "edge", "blur_type",
                    "blur_k", "close_k", "adaptive_block", "adaptive_c",
                    "clahe_clip", "fit", "d_mm", "err_mm"]

BASELINE = {"edge": "otsu", "blur_type": "gaussian", "blur_k": 5,
            "close_k": 5, "adaptive_block": 101, "adaptive_c": 5,
            "clahe_clip": 2.0}


def build_grid():
    """Daftar config: (nama, dict parameter). OFAT di sekitar baseline."""
    grid = []

    def add(name, **over):
        cfg = dict(BASELINE)
        cfg.update(over)
        grid.append((name, cfg))

    add("baseline_otsu")
    add("blur3", blur_k=3)
    add("blur7", blur_k=7)
    add("close3", close_k=3)
    add("close7", close_k=7)
    add("adaptive_b51", edge="adaptive", adaptive_block=51)
    add("adaptive_b101", edge="adaptive", adaptive_block=101)
    add("adaptive_b151", edge="adaptive", adaptive_block=151)
    add("adaptive_c2", edge="adaptive", adaptive_c=2)
    add("adaptive_c10", edge="adaptive", adaptive_c=10)
    add("clahe_1", edge="clahe-otsu", clahe_clip=1.0)
    add("clahe_2", edge="clahe-otsu", clahe_clip=2.0)
    add("clahe_4", edge="clahe-otsu", clahe_clip=4.0)
    add("canny-steger", edge="canny-steger")
    add("canny-zernike", edge="canny-zernike")
    add("bilateral", blur_type="bilateral")
    return grid


def _done_keys(combined_csv):
    """(photo, image_type, config-key) yang sudah ada di CSV gabungan.
    Config-key = edge|blur_type|blur_k|close_k|adaptive_block|
    adaptive_c|clahe_clip. Dipakai --resume. Angka dinormalisasi
    (int vs float: '5' dan '5.0' dianggap sama) supaya cocok dengan
    _config_key."""
    done = set()
    if not combined_csv or not os.path.isfile(combined_csv):
        return done
    try:
        with open(combined_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                try:
                    key = (row.get("photo", ""), row.get("image_type", ""),
                           row.get("edge", ""), row.get("blur_type", ""),
                           str(int(float(row.get("blur_k", "") or 0))),
                           str(int(float(row.get("close_k", "") or 0))),
                           str(int(float(row.get("adaptive_block", "")
                                       or 0))),
                           str(float(row.get("adaptive_c", "") or 0)),
                           str(float(row.get("clahe_clip", "") or 0)))
                except (TypeError, ValueError):
                    continue
                done.add(key)
    except Exception:
        return set()
    return done


def _config_key(cfg):
    """Kunci config yang sama formatnya dengan _done_keys."""
    return (cfg["edge"], cfg["blur_type"], str(int(cfg["blur_k"])),
            str(int(cfg["close_k"])), str(int(cfg["adaptive_block"])),
            str(float(cfg["adaptive_c"])), str(float(cfg["clahe_clip"])))


def _config_done(done, photo_file, model_display, cfg):
    """True bila (foto, model, config) sudah ada di CSV gabungan."""
    ek = _config_key(cfg)
    return (photo_file, model_display) + ek in done


def _make_args(input_dir, list_file, output, mm_px, model, cfg,
               saved_sr_dir, save_sr_dir, resume, sample):
    """Namespace args untuk run_batch / run_measure_saved.
    PENTING: input_dir sengaja None — foto datang dari list_file saja.
    _collect_batch_photos MENGGABUNG input_dir + list, jadi kalau
    keduanya diisi, tiap foto diproses DUA kali (duplikat di CSV)."""
    return SimpleNamespace(
        input=None, input_dir=None, list=list_file,
        photo_dir=input_dir, output=output, resume=resume,
        sample=None, seed=0, chunk_size=50, batch_size=10,
        mm_px=mm_px, model=model, edge=cfg["edge"],
        blur_k=cfg["blur_k"], close_k=cfg["close_k"],
        blur_type=cfg["blur_type"],
        adaptive_block=cfg["adaptive_block"],
        adaptive_c=cfg["adaptive_c"], clahe_clip=cfg["clahe_clip"],
        save_sr_dir=save_sr_dir, save_sr_format="png",
        saved_sr_dir=saved_sr_dir, sr_root=None, sr_work_dir=None,
        clean_root=None, timeout=1800, offline=False,
        prefer_clean=False, alarm=False, keep_work=False)


def _merge_parts(parts_dir, combined_csv):
    """Gabung semua CSV per-config jadi SATU CSV panjang (tulis ulang
    dari nol — idempotent). Satu baris per (foto, lubang, jenis
    gambar, config, fit)."""
    rows = []
    for name in sorted(os.listdir(parts_dir)):
        if not name.endswith(".csv"):
            continue
        path = os.path.join(parts_dir, name)
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("hole_id") in ("", "RINGKASAN"):
                        continue
                    model = row.get("model", "")
                    image_type = MODEL_DISPLAY.get(model, model)
                    base = {"photo": row.get("photo_file", ""),
                            "hole": row.get("hole_id", ""),
                            "image_type": image_type,
                            "edge": row.get("edge", ""),
                            "blur_type": row.get("blur_type", ""),
                            "blur_k": row.get("blur_k", ""),
                            "close_k": row.get("close_k", ""),
                            "adaptive_block": row.get("adaptive_block", ""),
                            "adaptive_c": row.get("adaptive_c", ""),
                            "clahe_clip": row.get("clahe_clip", "")}
                    for fit, d_col, e_col in (
                            ("mic", "d_mm", "err_mm"),
                            ("kasa", "d_mm_kasa", "err_mm_kasa"),
                            ("ransac", "d_mm_ransac", "err_mm_ransac")):
                        d = row.get(d_col, "")
                        e = row.get(e_col, "")
                        if d == "" or e == "":
                            continue
                        r = dict(base)
                        r.update({"fit": fit, "d_mm": d, "err_mm": e})
                        rows.append(r)
        except Exception as exc:  # noqa: BLE001 — file rusak dilewati
            print(f"  gabung: lewati {name} ({exc})")
    rows.sort(key=lambda r: (r["photo"], r["image_type"], r["edge"],
                             r["blur_k"], r["close_k"], r["hole"],
                             r["fit"]))
    with open(combined_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COMBINED_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Sweep segmentasi + SR: uji semua metode tepi + "
                    "parameter segmentasi di 600 foto sample (sekali "
                    "upscale, ukur berkali-kali). Output SATU CSV gabungan.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True,
                    help="folder foto sample (mis. D:\\captures_sr_sample)")
    ap.add_argument("--mm-px", type=float, default=None,
                    help="mm/px kalibrasi w_plat (acuan 4K); default "
                         "0.11592 (10L lama, posisi foto sweep v2)")
    ap.add_argument("--output", default=None,
                    help="CSV gabungan output (default: "
                         "sweep_segmentasi_sr.csv di folder kerja)")
    ap.add_argument("--model", default="all",
                    choices=["raw", "bicubic", "edsr", "hat", "realesrgan",
                             "real-esrgan", "all"],
                    help="model SR yang dijalankan (default: all)")
    ap.add_argument("--sample", type=int, default=None,
                    help="hanya N foto acak (uji jalan; pakai --seed)")
    ap.add_argument("--seed", type=int, default=0,
                    help="benih acak --sample (default 0)")
    ap.add_argument("--resume", action="store_true",
                    help="lewati config/foto yang sudah ada di CSV gabungan")
    ap.add_argument("--configs", nargs="+", default=None,
                    help="hanya config bernama ini (mis. baseline_otsu "
                         "canny-zernike); default: semua 16 config")
    ap.add_argument("--saved-sr-dir", default=None,
                    help="folder crop SR tersimpan (PNG); bila tidak "
                         "diisi, dipakai <output>.sr_crops dan Fase A "
                         "membuatnya dulu")
    ap.add_argument("--alarm", action="store_true",
                    help="bunyi alarm Windows saat selesai")
    args = ap.parse_args(argv)

    def _alarm(title, msg):
        if args.alarm:
            try:
                from alarm_notify import send_alarm
                send_alarm(title, msg)
            except Exception:
                pass

    out_csv = args.output or os.path.join(
        os.getcwd(), "sweep_segmentasi_sr.csv")
    stem, _ext = os.path.splitext(out_csv)
    parts_dir = stem + ".parts"
    saved_dir = args.saved_sr_dir or (stem + ".sr_crops")
    os.makedirs(parts_dir, exist_ok=True)

    exts = (".png", ".jpg", ".jpeg")
    photos = sorted(n for n in os.listdir(args.input_dir)
                    if n.lower().endswith(exts))
    if not photos:
        print(f"Tidak ada foto di {args.input_dir}")
        return 2
    if args.sample is not None and args.sample < len(photos):
        rng = random.Random(args.seed)
        photos = sorted(rng.sample(photos, args.sample))
        print(f"--sample: {len(photos)} foto acak dari folder "
              f"(seed {args.seed}).")
    print(f"foto: {len(photos)} | output: {out_csv}")
    print(f"parts: {parts_dir} | crop SR tersimpan: {saved_dir}")

    model = "realesrgan" if args.model == "real-esrgan" else args.model
    wanted = usm.MODELS_ALL if model == "all" else [model]
    if "raw" not in wanted:
        wanted = ["raw"] + wanted
    wanted_disp = [MODEL_DISPLAY[m] for m in wanted]

    grid = build_grid()
    if args.configs:
        grid = [(n, c) for n, c in grid if n in args.configs]
        if not grid:
            print(f"Config tidak dikenal: {args.configs}")
            return 2
    print(f"config: {len(grid)} ({', '.join(n for n, _ in grid)})")

    done = _done_keys(out_csv) if args.resume else set()
    if args.resume and done:
        print(f"--resume: {len(done)} baris foto-model-config sudah ada.")

    # Daftar foto sementara (satu file list untuk semua sub-run).
    tmp_list = os.path.join(tempfile.gettempdir(),
                            "sweep_segmentasi_photos.txt")
    with open(tmp_list, "w", encoding="utf-8") as fh:
        for n in photos:
            fh.write(n + "\n")

    t0 = time.time()
    for ci, (name, cfg) in enumerate(grid, 1):
        part_csv = os.path.join(parts_dir, f"{name}.csv")
        # Lewati config yang semua foto-model-nya sudah ada.
        if args.resume:
            missing = [p for p in photos
                       if not all(_config_done(done, p, md, cfg)
                                  for md in wanted_disp)]
            if not missing:
                print(f"[{ci}/{len(grid)}] {name}: sudah lengkap — dilewati")
                continue
        print(f"\n[{ci}/{len(grid)}] CONFIG {name}: edge={cfg['edge']} "
              f"blur {cfg['blur_type']} {cfg['blur_k']} | close "
              f"{cfg['close_k']} | adaptive block "
              f"{cfg['adaptive_block']} C {cfg['adaptive_c']} | clahe "
              f"{cfg['clahe_clip']}")
        sub = _make_args(args.input_dir, tmp_list, part_csv, args.mm_px,
                         model, cfg, saved_dir, saved_dir, True, None)
        try:
            if name == "baseline_otsu":
                # Fase A: upscale sekali + ukur baseline (bobot SR
                # dimuat sekali; crop SR disimpan PNG buat Fase B).
                rc = usm.run_batch(sub, _alarm)
            else:
                # Fase B: ukur ulang dari crop tersimpan (tanpa GPU).
                rc = usm.run_measure_saved(sub, _alarm)
            print(f"  -> {name}: rc={rc}, CSV {part_csv}")
        except Exception as exc:  # noqa: BLE001 — config gagal, lanjut
            print(f"  -> {name}: GAGAL ({type(exc).__name__}: {exc}) — "
                  "lanjut config berikut")
        # Refresh done dari CSV gabungan lama TIDAK cukup (merge di
        # akhir) — baca ulang done dari part CSV yang baru ditulis
        # supaya config berikut tidak mengulang foto yang baru selesai
        # bila driver diulang nanti; merge akhir yang menentukan.
        done = _done_keys(out_csv) if args.resume else set()

    n_rows = _merge_parts(parts_dir, out_csv)
    dt = time.time() - t0
    print(f"\n===== SWEEP SELESAI — {len(photos)} foto, {len(grid)} config, "
          f"{n_rows} baris, {dt / 60:.1f} menit =====")
    print(f"CSV gabungan: {out_csv}")
    _alarm("Sweep segmentasi selesai",
           f"{len(photos)} foto, {len(grid)} config, {n_rows} baris.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
