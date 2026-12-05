"""Sweep exposure + PWM + focus untuk mencapai METRIK 11/11 — cari
kombinasi yang memberi plateau ~95, edge_contrast ~94, gray_crop ~9,
esf_width ~1.9.

File BARU, umum (bukan L10 saja). Alasan (Eril, 6 Des 2026): metrik
11/11 itu UNIVERSAL, bukan khusus 10L — buktinya:
  10L foto 11/11 (28 foto): gray_crop 9,15, plateau 95,4,
      edge_contrast 93,8, esf_width 1,89 px, sat_frac 0.
  4L foto terbaik >=9/11 (4 foto): gray_crop 9,23, plateau 101,8,
      edge_contrast 101,8, esf_width 4,22 px, sat_frac 0.
  gray_crop ~9, plateau ~95-102, edge_contrast ~94-102 SAMA di 10L
  dan 4L. (esf_width beda karena skala px beda — di 4L lubang lebih
  besar di px, jadi lebar tepi dalam px lebih besar; itu wajar.)
Jadi target metriknya sama di ketinggian apa pun. Yang berubah dengan
tinggi hanyalah KOMBINASI (exposure/PWM/focus) yang dibutuhkan untuk
mencapai metrik itu — karena cahaya yang sampai ke sensor berubah
dengan jarak. Karena itu script ini TIDAK mengunci apa pun selain
sat/contrast/resolusi: exposure, PWM, dan focus SEMUA di-sweep.

Cara kerja: tiap kombinasi (exposure, PWM, focus) difoto 3x. Setelah
motret, langsung ukur otomatis (measure_eda.py) dan print, per
kombinasi: plateau, edge_contrast, gray_crop, esf_width, lolos, dan
apakah metriknya kena target (plateau 90-105, edge_contrast 88-105,
gray_crop 5-12, sat_frac 0). Kombinasi yang metriknya kena target DAN
lolos 11/11 adalah yang dicari.

Pakai:
  python sweep_metrics_11per11.py --dry-run
  python sweep_metrics_11per11.py
      (default: PWM 16,18,20,22,24 di e-2, focus 440,448,
       10 kombinasi x 3 ulang = 30 foto)
  python sweep_metrics_11per11.py --pwms 16,24,32 --exposures -2,-1 --focuses 448
  python sweep_metrics_11per11.py --focus 448   (kunci satu focus)
  python sweep_metrics_11per11.py --no-measure   (hanya motret)
  python sweep_metrics_11per11.py --no-arduino   (tanpa kontrol lampu)
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time

import cv2

CAMERA_INDEX = 0
ARDUINO_PORT = "COM6"
ARDUINO_BAUD = 9600
ARDUINO_SETTLE_SECONDS = 0.5
DISCARD_FRAMES = 5
SETTLE_SECONDS = 0.3

# Target metrik 11/11 (universal, dari data sweep 2 + sweep 4L).
# SEMUA metrik harus dipenuhi — bukan cuma plateau (Eril, 6 Des).
# esf_width: target ~1,89 px (10L 11/11); rentang longgar 1,5-2,5
# karena di ketinggian baru tepi cenderung lebih lebar.
TARGET = {"plateau": (90.0, 105.0),
          "edge_contrast": (88.0, 105.0),
          "gray_crop": (5.0, 12.0),
          "sat_frac": (0.0, 0.0),
          "esf_width_px": (1.5, 2.5)}
FOCUS = 448          # dipakai bila --focus diisi (satu focus dikunci)
SAT = 0
CONTRAST = 33
MM_PX = 0.11981      # kalibrasi 6 Des 2026 (posisi sekarang)
RESOLUTION = (3840, 2160)  # 4K
# Default: SEMUA parameter di-sweep (Eril: "parameter nya juga semua").
# exposure -2,-3 x PWM halus 16,18,20,22,24 x focus 436,440,444,448,452
# = 50 kombinasi x 3 ulang = 150 foto.
DEFAULT_PWMS = [16, 18, 20, 22, 24]
DEFAULT_EXPOSURES = [-2, -3]
DEFAULT_FOCUSES = [436, 440, 444, 448, 452]
REPEATS = 3


class ArduinoError(Exception):
    pass


class Arduino:
    def __init__(self, port=ARDUINO_PORT, baud=ARDUINO_BAUD,
                 settle_seconds=ARDUINO_SETTLE_SECONDS):
        self.port = port
        self.baud = baud
        self.settle_seconds = settle_seconds
        self.ser = None
        self.current = None

    def open(self):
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
                "USB, cek port di Device Manager, dan pastikan tidak ada "
                "program lain yang memakai port itu" % (self.port, self.baud, exc))
        time.sleep(2.0)
        self.current = None

    def set_pwm(self, level):
        level = int(level)
        if not 0 <= level <= 255:
            raise ArduinoError("PWM di luar 0-255: %r" % level)
        if self.ser is None:
            raise ArduinoError("port Arduino belum dibuka")
        if self.current == level:
            return
        try:
            self.ser.write(("%d\n" % level).encode("ascii"))
            self.ser.flush()
        except Exception as exc:
            raise ArduinoError("gagal kirim PWM %d ke %s: %s"
                               % (level, self.port, self.baud, exc))
        self.current = level
        time.sleep(self.settle_seconds)

    def close(self):
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:
            pass
        self.ser = None


def open_camera():
    cam = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cam.isOpened():
        return None
    try:
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    except Exception:
        pass
    return cam


def parse_int_list(text):
    return [int(v.strip()) for v in text.split(",") if v.strip()]


def main():
    ap = argparse.ArgumentParser(
        description="Sweep CAHAYA + FOCUS untuk mencapai METRIK 11/11 "
                    "(plateau ~95, edge_contrast ~94, gray_crop ~9, "
                    "esf_width ~1.9).")
    ap.add_argument("--photo-dir", default="D:/metrics_11per11",
                    help="folder output foto (default D:/metrics_11per11)")
    ap.add_argument("--pwms", default=",".join(map(str, DEFAULT_PWMS)),
                    help="daftar PWM dipisah koma (default 16,24,32,48,64,96,128)")
    ap.add_argument("--exposures", default=",".join(map(str, DEFAULT_EXPOSURES)),
                    help="daftar exposure dipisah koma (default -2)")
    ap.add_argument("--focus", type=int, default=None,
                    help="SATU focus yang dikunci (default: sweep focus)")
    ap.add_argument("--focuses", default=",".join(map(str, DEFAULT_FOCUSES)),
                    help="daftar focus dipisah koma, dipakai bila --focus "
                         "tidak diisi (default 440,448)")
    ap.add_argument("--repeats", type=int, default=REPEATS,
                    help="foto per kombinasi (default 3)")
    ap.add_argument("--mm-px", type=float, default=MM_PX,
                    help="mm/px kalibrasi untuk pengukuran "
                         "(default 0.11981)")
    ap.add_argument("--arduino-port", default=ARDUINO_PORT)
    ap.add_argument("--no-arduino", action="store_true",
                    help="tanpa kontrol lampu (PWM tidak diubah)")
    ap.add_argument("--no-measure", action="store_true",
                    help="hanya motret, JANGAN ukur")
    ap.add_argument("--dry-run", action="store_true",
                    help="tampilkan rencana saja, tanpa menyentuh kamera")
    args = ap.parse_args()

    try:
        pwms = parse_int_list(args.pwms)
        exposures = parse_int_list(args.exposures)
        focuses = ([args.focus] if args.focus is not None
                   else parse_int_list(args.focuses))
    except ValueError as exc:
        print("ERROR: --pwms/--exposures/--focuses harus angka dipisah koma: %s" % exc)
        return 1
    combos = [(e, p, f) for e in exposures for p in pwms for f in focuses]
    total = len(combos) * args.repeats
    print("SWEEP METRIK 11/11 — cari kombinasi exposure+PWM+focus yang "
          "memberi plateau ~95, edge_contrast ~94, gray_crop ~9, "
          "esf_width ~1.9")
    print("  exposure           : %s" % exposures)
    print("  PWM                : %s" % pwms)
    print("  focus              : %s" % focuses)
    print("  kombinasi          : %d" % len(combos))
    print("  ulangan per kombinasi: %d" % args.repeats)
    print("  resolusi           : 4K (%dx%d)" % RESOLUTION)
    print("  sat %d, contrast %d" % (SAT, CONTRAST))
    print("  total foto         : %d" % total)
    print("  output             : %s" % args.photo_dir)
    print("  mm/px ukur         : %.5f" % args.mm_px)
    print("  Arduino            : %s"
          % ("TIDAK ADA (--no-arduino)" if args.no_arduino
             else "%s baud %d" % (args.arduino_port, ARDUINO_BAUD)))
    print("  ukur otomatis      : %s" % ("TIDAK (--no-measure)"
                                         if args.no_measure else "YA"))
    if args.dry_run:
        print("DRY-RUN — kamera tidak disentuh.")
        return 0

    try:
        os.makedirs(args.photo_dir, exist_ok=True)
    except OSError as exc:
        print("ERROR: tidak bisa membuat --photo-dir %s: %s"
              % (args.photo_dir, exc))
        return 1

    arduino = None
    if not args.no_arduino:
        arduino = Arduino(args.arduino_port, ARDUINO_BAUD)
        try:
            arduino.open()
        except ArduinoError as exc:
            print("ERROR Arduino: %s" % exc)
            return 1

    cam = open_camera()
    if cam is None:
        print("ERROR: kamera tidak bisa dibuka. Tutup program lain yang "
              "memakai kamera (browser / aplikasi lain), lalu coba lagi.")
        if arduino is not None:
            arduino.close()
        return 1
    try:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, float(RESOLUTION[0]))
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, float(RESOLUTION[1]))
        for _ in range(DISCARD_FRAMES):
            try:
                cam.read()
            except Exception:
                pass
        w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    except Exception:
        w, h = 0, 0
    if w != RESOLUTION[0] or h != RESOLUTION[1]:
        print("ERROR: kamera menolak resolusi 4K (%dx%d). Berhenti." % (w, h))
        cam.release()
        if arduino is not None:
            arduino.close()
        return 1

    n_ok = 0
    n_hitam = 0
    try:
        try:
            cam.set(cv2.CAP_PROP_CONTRAST, float(CONTRAST))
            cam.set(cv2.CAP_PROP_SATURATION, float(SAT))
        except Exception:
            pass
        time.sleep(SETTLE_SECONDS)
        for (exposure, pwm, focus) in combos:
            if arduino is not None:
                arduino.set_pwm(pwm)
            try:
                cam.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
                cam.set(cv2.CAP_PROP_FOCUS, float(focus))
            except Exception:
                pass
            time.sleep(SETTLE_SECONDS)
            for _ in range(DISCARD_FRAMES):
                try:
                    cam.read()
                except Exception:
                    pass
            for rep in range(1, args.repeats + 1):
                ok, fr = cam.read()
                if not ok or fr is None:
                    print("  e%d b%d f%d r%d: GAGAL baca frame"
                          % (exposure, pwm, focus, rep), flush=True)
                    continue
                try:
                    import numpy as np
                    mean = float(np.mean(cv2.cvtColor(
                        fr, cv2.COLOR_BGR2GRAY)))
                except Exception:
                    mean = -1.0
                nama = ("m11_e%d_b%d_f%d_r%d.png"
                        % (exposure, pwm, focus, rep))
                path = os.path.join(args.photo_dir, nama)
                cv2.imwrite(path, fr)
                n_ok += 1
                flag = ""
                if mean < 10:
                    n_hitam += 1
                    flag = "  <-- FRAME HITAM! (mean %.1f)" % mean
                print("  e%d b%d f%d r%d: %s (gray-mean %.1f)%s"
                      % (exposure, pwm, focus, rep, nama, mean, flag), flush=True)
    finally:
        try:
            cam.release()
        except Exception:
            pass
        if arduino is not None:
            arduino.close()

    print("SELESAI: %d foto tersimpan di %s (frame hitam: %d)"
          % (n_ok, args.photo_dir, n_hitam))
    if args.no_measure or n_ok == 0:
        return 0
    return measure_and_summarize(args)


def measure_and_summarize(args):
    """Ukur otomatis (measure_eda.py) + ringkasan per kombinasi:
    metrik (plateau, edge_contrast, gray_crop, esf_width) + lolos,
    dan apakah metrik kena target."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    measure_py = os.path.join(script_dir, "measure_eda.py")
    out_csv = os.path.join(args.photo_dir, "eda_measurements.csv")
    print("\n--- MENGUKUR (otomatis, mm/px %.5f) ---" % args.mm_px, flush=True)
    if not os.path.isfile(measure_py):
        print("GAGAL ukur: measure_eda.py tidak ketemu di %s" % script_dir)
        return 1
    cmd = [sys.executable, measure_py, args.photo_dir,
           "--mm-px", str(args.mm_px), "--output", out_csv]
    try:
        proc = subprocess.run(cmd, capture_output=False, text=True)
    except Exception as exc:
        print("GAGAL jalankan measure_eda.py: %s" % exc)
        return 1
    if proc.returncode != 0:
        print("measure_eda.py berhenti dengan kode %d — cek pesan di atas."
              % proc.returncode)
        return 1
    cands = []
    if os.path.isfile(out_csv):
        cands.append(out_csv)
    cands.extend(glob.glob(os.path.join(args.photo_dir,
                                        "eda_measurements_*.csv")))
    if not cands:
        print("Ukur selesai tapi CSV hasil tidak ketemu di %s"
              % args.photo_dir)
        return 1
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    csv_path = cands[0]
    print("\nHasil ukur: %s" % csv_path)
    _print_metric_summary(csv_path)
    return 0


def _in_target(metric, value):
    lo, hi = TARGET[metric]
    return lo <= value <= hi


def _print_metric_summary(csv_path):
    """Ringkasan per kombinasi (exposure, PWM): metrik median + lolos.
    Target: plateau 90-105, edge_contrast 88-105, gray_crop 5-12,
    sat_frac 0."""
    try:
        rows = list(csv.DictReader(open(csv_path, newline="",
                                        encoding="utf-8")))
    except Exception as exc:
        print("Tidak bisa baca CSV hasil: %s" % exc)
        return
    if not rows:
        print("CSV hasil kosong.")
        return

    def _tol(gt):
        return 0.05 if gt < 5 else (0.10 if gt < 10 else 0.20)

    def _f(r, key):
        try:
            return float(r.get(key) or "nan")
        except (TypeError, ValueError):
            return float("nan")

    combos = {}
    for r in rows:
        err = _f(r, "err_mic_otsu_wplat_mm")
        gt = _f(r, "gt_mm")
        if err != err or gt != gt:
            continue
        f = r.get("photo_file", "?")
        m = re.search(r"_e(-?\d+)_b(\d+)_f(\d+)_r\d+\.png$", f)
        key = ("e%s/b%s/f%s" % m.groups()) if m else "?"
        d = combos.setdefault(key, {"lolos": 0, "n": 0, "mae": 0.0,
                                    "plateau": [], "edge": [], "gray": [],
                                    "esf": [], "sat": [], "fotos": {}})
        d["n"] += 1
        d["mae"] += abs(err)
        if abs(err) <= _tol(gt):
            d["lolos"] += 1
        d["plateau"].append(_f(r, "plateau"))
        d["edge"].append(_f(r, "edge_contrast"))
        d["gray"].append(_f(r, "gray_crop"))
        d["esf"].append(_f(r, "esf_width_px"))
        d["sat"].append(_f(r, "sat_frac"))
        d["fotos"][f] = d["fotos"].get(f, 0) + (1 if abs(err) <= _tol(gt) else 0)
    print("\n=== HASIL SWEEP METRIK 11/11 (MIC, GT VMS) ===")
    print("  Target SEMUA metrik: plateau 90-105, edge_contrast 88-105, "
          "gray_crop 5-12, sat_frac 0, esf_width 1.5-2.5")
    print("  Tujuan: cari kombinasi yang METRIK-nya terpenuhi semua — "
          "total 11/11 TIDAK dipedulikan dulu (Eril, 6 Des).")
    def _med(vals):
        v = sorted(x for x in vals if x == x)
        if not v:
            return float("nan")
        n = len(v)
        return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    # Ranking: jumlah metrik terpenuhi (dari 5), lalu lolos.
    ranked = []
    for key in sorted(combos):
        d = combos[key]
        pl, ec, gc = _med(d["plateau"]), _med(d["edge"]), _med(d["gray"])
        esf, sat = _med(d["esf"]), _med(d["sat"])
        n_foto = len(d["fotos"])
        n11 = sum(1 for v in d["fotos"].values() if v == 11)
        met_ok = sum([_in_target("plateau", pl),
                      _in_target("edge_contrast", ec),
                      _in_target("gray_crop", gc),
                      _in_target("sat_frac", sat),
                      _in_target("esf_width_px", esf)])
        ranked.append((key, met_ok, pl, ec, gc, esf, sat,
                       d["lolos"], d["n"], n_foto, n11))
    ranked.sort(key=lambda t: (-t[1], -t[7]))
    for (key, met_ok, pl, ec, gc, esf, sat,
         lolos, n, n_foto, n11) in ranked:
        print("  %s: METRIK %d/5 | plateau %.1f%s edge %.1f%s gray %.1f%s "
              "esf %.2f%s sat %.2f%s | lolos %d/%d (%d foto, %d foto 11/11)"
              % (key, met_ok,
                 pl, " OK" if _in_target("plateau", pl) else " --",
                 ec, " OK" if _in_target("edge_contrast", ec) else " --",
                 gc, " OK" if _in_target("gray_crop", gc) else " --",
                 esf, " OK" if _in_target("esf_width_px", esf) else " --",
                 sat, " OK" if _in_target("sat_frac", sat) else " --",
                 lolos, n, n_foto, n11))
    print("---")
    full = [t for t in ranked if t[1] == 5]
    if full:
        print("Kombinasi yang SEMUA METRIK-nya terpenuhi (5/5):")
        for t in full:
            print("  %s: lolos %d/%d (%d foto, %d foto 11/11)"
                  % (t[0], t[7], t[8], t[9], t[10]))
    else:
        best = ranked[0] if ranked else None
        if best:
            print("TIDAK ADA kombinasi yang semua metriknya terpenuhi.")
            print("Terbaik: %s dengan %d/5 metrik "
                  "(plateau %.1f, edge %.1f, gray %.1f, esf %.2f, sat %.2f)"
                  % (best[0], best[1], best[2], best[3], best[4],
                     best[5], best[6]))


if __name__ == "__main__":
    sys.exit(main())
