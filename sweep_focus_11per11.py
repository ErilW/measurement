"""Sweep FOCUS khusus untuk setting TERBAIK 10L — cari focus yang
memberi 11/11 secara REPRODUCIBLE (berulang, bukan kebetulan sekali).

File BARU, khusus untuk ini (Eril, 6 Des 2026: jangan pakai code lama).
Setting SUDAH MATI (tidak di-sweep lagi):
  exposure -2, PWM 16, resolusi 4K, sat 0, contrast 33.
  (Setting terbaik sweep 2: e-2/f448/b16, 58/66 = 87,9%, MAE 0,080 —
  satu-satunya yang r1+r2 dua-duanya 11/11.)
Yang di-sweep HANYA focus (lensa), karena kamera baru dipindah balik
ke 10L dan mm/px berubah 0.11592 -> 0.11981 (+3,35%) — focus optimal
di posisi baru ini belum tentu 448 lagi.

Cara kerja: tiap nilai focus difoto N kali (default 3). Focus disebut
REPRODUCIBLE 11/11 bila SEMUA ulangannya 11/11. Setelah motret,
langsung ukur otomatis (measure_eda.py, mm/px 0.11981) dan print
ringkasan per focus.

Pakai:
  python sweep_focus_11per11.py --dry-run
  python sweep_focus_11per11.py
      (focus 430-470 langkah 2, 3 ulang = 63 foto, motret + ukur)
  python sweep_focus_11per11.py --focus-lo 440 --focus-hi 460 --step 2 --repeats 5
  python sweep_focus_11per11.py --no-measure   (hanya motret)
  python sweep_focus_11per11.py --no-arduino   (tanpa kontrol lampu)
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

# Setting MATI (terbaik 10L).
EXPOSURE = -2
PWM = 16
SAT = 0
CONTRAST = 33
MM_PX_10L = 0.11981  # kalibrasi 6 Des 2026 (hor 0.11967 + ver 0.11996)
RESOLUTION = (3840, 2160)  # 4K
FOCUS_LO = 430
FOCUS_HI = 470
FOCUS_STEP = 2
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


def main():
    ap = argparse.ArgumentParser(
        description="Sweep FOCUS khusus setting terbaik 10L (e-2/b16) — "
                    "cari focus yang memberi 11/11 REPRODUCIBLE.")
    ap.add_argument("--photo-dir", default="D:/focus_11per11",
                    help="folder output foto (default D:/focus_11per11)")
    ap.add_argument("--focus-lo", type=int, default=FOCUS_LO,
                    help="focus terendah (default 430)")
    ap.add_argument("--focus-hi", type=int, default=FOCUS_HI,
                    help="focus tertinggi (default 470)")
    ap.add_argument("--step", type=int, default=FOCUS_STEP,
                    help="langkah focus (default 2)")
    ap.add_argument("--repeats", type=int, default=REPEATS,
                    help="foto per focus (default 3)")
    ap.add_argument("--exposure", type=int, default=EXPOSURE,
                    help="exposure, FIXED (default -2)")
    ap.add_argument("--pwm", type=int, default=PWM,
                    help="PWM lampu, FIXED (default 16)")
    ap.add_argument("--mm-px", type=float, default=MM_PX_10L,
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

    focuses = list(range(args.focus_lo, args.focus_hi + 1, args.step))
    total = len(focuses) * args.repeats
    print("SWEEP FOCUS 11/11 — setting TERBAIK 10L (e%d/b%d, FIXED)"
          % (args.exposure, args.pwm))
    print("  focus              : %d..%d langkah %d (%d nilai)"
          % (args.focus_lo, args.focus_hi, args.step, len(focuses)))
    print("  ulangan per focus  : %d" % args.repeats)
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
        if arduino is not None:
            arduino.set_pwm(args.pwm)
        try:
            cam.set(cv2.CAP_PROP_EXPOSURE, float(args.exposure))
            cam.set(cv2.CAP_PROP_CONTRAST, float(CONTRAST))
            cam.set(cv2.CAP_PROP_SATURATION, float(SAT))
        except Exception:
            pass
        time.sleep(SETTLE_SECONDS)
        for focus in focuses:
            try:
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
                    print("  f%d r%d: GAGAL baca frame"
                          % (focus, rep), flush=True)
                    continue
                try:
                    import numpy as np
                    mean = float(np.mean(cv2.cvtColor(
                        fr, cv2.COLOR_BGR2GRAY)))
                except Exception:
                    mean = -1.0
                nama = ("f11_e%d_b%d_f%d_r%d.png"
                        % (args.exposure, args.pwm, focus, rep))
                path = os.path.join(args.photo_dir, nama)
                cv2.imwrite(path, fr)
                n_ok += 1
                flag = ""
                if mean < 10:
                    n_hitam += 1
                    flag = "  <-- FRAME HITAM! (mean %.1f)" % mean
                print("  f%d r%d: %s (gray-mean %.1f)%s"
                      % (focus, rep, nama, mean, flag), flush=True)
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
    """Ukur otomatis (measure_eda.py) + ringkasan per focus.
    Focus REPRODUCIBLE 11/11 = semua ulangannya 11/11."""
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
    _print_focus_summary(csv_path, args.repeats)
    return 0


def _print_focus_summary(csv_path, repeats):
    """Ringkasan per focus dari CSV measure_eda.py. Hanya MIC + GT VMS."""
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

    per_focus = {}   # focus -> {foto: lolos}
    per_photo = {}
    for r in rows:
        try:
            err = float(r.get("err_mic_otsu_wplat_mm") or "nan")
            gt = float(r.get("gt_mm") or "nan")
        except (TypeError, ValueError):
            continue
        if err != err or gt != gt:
            continue
        ok = abs(err) <= _tol(gt)
        f = r.get("photo_file", "?")
        m = re.search(r"_f(\d+)_r\d+\.png$", f)
        focus = int(m.group(1)) if m else -1
        d = per_photo.setdefault(f, [0, 0])
        d[0] += 1 if ok else 0
        d[1] += 1
        per_focus.setdefault(focus, {})[f] = d
    print("\n=== HASIL SWEEP FOCUS 11/11 (MIC, GT VMS) ===")
    print("  (REPRODUCIBLE 11/11 = SEMUA ulangan di focus itu 11/11)")
    best = []
    for focus in sorted(per_focus):
        fotos = per_focus[focus]
        lolos_list = sorted(v[0] for v in fotos.values())
        n11 = sum(1 for v in lolos_list if v == 11)
        n_foto = len(lolos_list)
        repro = "REPRODUCIBLE 11/11" if (n_foto > 0 and n11 == n_foto) else ""
        if n11 > 0:
            best.append((focus, n11, n_foto))
        print("  focus %d: %d/%d foto 11/11  (lolos per foto: %s) %s"
              % (focus, n11, n_foto, lolos_list, repro))
    print("---")
    if best:
        print("Focus yang pernah 11/11:")
        for focus, n11, n_foto in best:
            print("  focus %d: %d/%d foto 11/11" % (focus, n11, n_foto))
    else:
        print("TIDAK ADA focus yang memberi 11/11 sama sekali.")
    total_11 = sum(1 for v in per_photo.values() if v[0] == 11 and v[1] == 11)
    print("TOTAL: %d/%d foto 11/11" % (total_11, len(per_photo)))


if __name__ == "__main__":
    sys.exit(main())
