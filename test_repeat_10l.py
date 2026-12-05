"""Tes repeatability setting TERBAIK di 10L — exposure + PWM + focus FIXED.

File KHUSUS 10L (Eril, 6 Des 2026: jangan pakai test_repeat_4l untuk
10L, bikin file baru). Kamera sudah dibalikkan ke 10L.

5 setting terbaik sweep 2 (10L, 7701 foto), focus DIKUNCI (nilai sudah
dari sweep 10L, tidak peak-find):
  (-2, 16, 448)   TERBAIK: 58/66 = 87,9%, MAE 0,080, bias +0,060
                  satu-satunya setting yang r1+r2 dua-duanya 11/11
  (-4, 64, 442)   37/44 = 84,1%, MAE 0,080, bias +0,050
  (-2, 16, 446)   55/66 = 83,3%, MAE 0,091, bias +0,055
  (-2, 16, 468)   54/66 = 81,8%, MAE 0,094, bias +0,053
  (-2, 16, 466)   53/66 = 80,3%, MAE 0,087, bias +0,037
Focus per setting (dikunci): 448, 442, 446, 468, 466.
Kalau combo tidak diberi focus (cuma exposure,PWM), focus dicari lagi
(peak-find 3 level di sekitar --focus-center, default 448).
Sat 0, contrast 33, resolusi 4K (bisa diubah --resolution).
Foto BARU (fresh capture, 10 ulang per setting = 50 foto).
SATU PERINTAH: motret + langsung ukur (mm/px 0.11981, kalibrasi
6 Des 2026: hor 0.11967 + ver 0.11996, median), hasil lolos per
foto + per setting langsung diprint di akhir. Tidak perlu jalankan
measure_eda.py terpisah. Pakai --no-measure bila hanya mau motret
saja.

Pakai:
  python test_repeat_10l.py --dry-run
  python test_repeat_10l.py                       (5 setting x 10 ulang = 50 foto, motret + ukur)
  python test_repeat_10l.py --repeats 5           (5 setting x 5 ulang = 25 foto)
  python test_repeat_10l.py --combos="-2,16,448"  (cuma setting terbaik)
  python test_repeat_10l.py --combos="-2,16"      (tanpa focus -> peak-find)
  python test_repeat_10l.py --resolution 720      (uji di 720p)
  python test_repeat_10l.py --no-measure          (hanya motret, tanpa ukur)
  python test_repeat_10l.py --no-arduino          (tanpa kontrol lampu)
"""
import argparse
import os
import sys
import time

import cv2

CAMERA_INDEX = 0
ARDUINO_PORT = "COM6"
ARDUINO_BAUD = 9600
ARDUINO_SETTLE_SECONDS = 0.5
DISCARD_FRAMES = 5
SETTLE_SECONDS = 0.3

RESOLUTIONS = {
    "4K": (3840, 2160),
    "2K": (2560, 1440),
    "1080": (1920, 1080),
    "720": (1280, 720),
}
FOCUS_10L = 448
FOCUS_MIN = 0
FOCUS_MAX = 1000
FOCUS_WINDOW = 100
SAT = 0
CONTRAST = 33
# 5 setting terbaik sweep 2 (10L), focus dikunci.
DEFAULT_COMBOS = [(-2, 16, 448), (-4, 64, 442), (-2, 16, 446),
                  (-2, 16, 468), (-2, 16, 466)]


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
                               % (level, self.port, exc))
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


def set_camera_resolution(cam, width, height):
    try:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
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


def sharpness(frame):
    """Ketajaman frame: variansi Laplacian pada grayscale."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    except Exception:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def find_focus(cam, center, window, preview_width=1280):
    """Cari focus paling tajam di sekitar center (3 level: 50 -> 10 -> 2).
    Kembalikan (focus, sharp) terbaik, atau (None, None) bila gagal."""
    cache = {}

    def sharp_at_fast(focus):
        if focus in cache:
            return cache[focus]
        try:
            cam.set(cv2.CAP_PROP_FOCUS, float(focus))
        except Exception:
            pass
        time.sleep(0.15)
        for _ in range(2):
            try:
                cam.read()
            except Exception:
                pass
        try:
            ok, fr = cam.read()
        except Exception:
            ok, fr = False, None
        if not ok or fr is None:
            cache[focus] = 0.0
            return 0.0
        fh, fw = fr.shape[:2]
        scale = min(1.0, preview_width / float(fw))
        if scale < 1.0:
            fr = cv2.resize(fr, (int(fw * scale), int(fh * scale)),
                            interpolation=cv2.INTER_LINEAR)
        s = sharpness(fr)
        cache[focus] = s
        return s

    def sweep(lo, hi, step):
        best_f, best_s = None, -1.0
        f = lo
        while f <= hi:
            s = sharp_at_fast(f)
            if s > best_s:
                best_f, best_s = f, s
            f += step
        return best_f, best_s

    lo = max(FOCUS_MIN, center - window)
    hi = min(FOCUS_MAX, center + window)
    best_f, best_s = sweep(lo, hi, 50)
    if best_f is None:
        return None, None
    lo = max(FOCUS_MIN, best_f - 50)
    hi = min(FOCUS_MAX, best_f + 50)
    best_f, best_s = sweep(lo, hi, 10)
    lo = max(FOCUS_MIN, best_f - 10)
    hi = min(FOCUS_MAX, best_f + 10)
    best_f, best_s = sweep(lo, hi, 2)
    return best_f, best_s


def parse_combos(text):
    """'exposure,PWM[,focus];...' -> list (exposure, pwm, focus|None).
    Focus yang diberi = DIKUNCI (tidak peak-find). Tanpa focus = peak-find."""
    out = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        vals = [v.strip() for v in part.split(",")]
        if len(vals) == 2:
            out.append((int(vals[0]), int(vals[1]), None))
        elif len(vals) == 3:
            out.append((int(vals[0]), int(vals[1]), int(vals[2])))
        else:
            raise ValueError("combo harus 'exposure,PWM' atau "
                             "'exposure,PWM,focus': %r" % part)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Tes repeatability 5 setting TERBAIK di 10L.")
    ap.add_argument("--photo-dir", default="D:/repeat_10l",
                    help="folder output foto (default D:/repeat_10l)")
    ap.add_argument("--prefix", default="rep10l",
                    help="prefix nama foto (default rep10l)")
    ap.add_argument("--repeats", type=int, default=10,
                    help="berapa foto per setting (default 10)")
    ap.add_argument("--resolution", default="4K",
                    choices=list(RESOLUTIONS),
                    help="resolusi foto (default 4K)")
    ap.add_argument("--focus-center", type=int, default=FOCUS_10L,
                    help="pusat pencarian focus bila combo tanpa focus "
                         "(default 448)")
    ap.add_argument("--focus-window", type=int, default=FOCUS_WINDOW,
                    help="jendela pencarian focus di sekitar center (default +-100)")
    ap.add_argument("--combos", default=None,
                    help="daftar combo 'exposure,PWM[,focus]' dipisah ';', "
                         "misal \"-2,16,448\" (default 5 setting terbaik "
                         "10L, focus dikunci)")
    ap.add_argument("--arduino-port", default=ARDUINO_PORT)
    ap.add_argument("--no-arduino", action="store_true",
                    help="tanpa kontrol lampu (PWM tidak diubah)")
    ap.add_argument("--no-measure", action="store_true",
                    help="hanya motret, JANGAN ukur (default: motret + "
                         "langsung ukur, satu perintah, hasil langsung keluar)")
    ap.add_argument("--mm-px", type=float, default=0.11981,
                    help="mm/px kalibrasi w_plat 4K untuk pengukuran "
                         "(default 0.11981 = kalibrasi 6 Des 2026, "
                         "hor 0.11967 + ver 0.11996, median; ganti bila "
                         "kalibrasi berubah)")
    ap.add_argument("--dry-run", action="store_true",
                    help="tampilkan rencana saja, tanpa menyentuh kamera")
    args = ap.parse_args()

    try:
        combos = parse_combos(args.combos) if args.combos else list(DEFAULT_COMBOS)
    except ValueError as exc:
        print("ERROR: %s" % exc)
        return 1
    width, height = RESOLUTIONS[args.resolution]
    total = len(combos) * args.repeats
    print("REPEATABILITY 10L — 5 setting TERBAIK (focus fixed)")
    print("  prefix foto         : %s" % args.prefix)
    print("  setting (exposure, PWM, focus): %s" % (combos,))
    print("  resolusi            : %s (%dx%d)" % (args.resolution, width, height))
    print("  sat %d, contrast %d" % (SAT, CONTRAST))
    print("  ulangan per setting : %d" % args.repeats)
    print("  total foto          : %d" % total)
    print("  output              : %s" % args.photo_dir)
    print("  Arduino             : %s"
          % ("TIDAK ADA (--no-arduino)" if args.no_arduino
             else "%s baud %d" % (args.arduino_port, ARDUINO_BAUD)))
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
    ok, w, h = set_camera_resolution(cam, width, height)
    if not ok:
        print("ERROR: kamera menolak resolusi %s (%dx%d). Berhenti."
              % (args.resolution, w, h))
        cam.release()
        if arduino is not None:
            arduino.close()
        return 1

    n_ok = 0
    n_hitam = 0
    try:
        for (exposure, pwm, focus_locked) in combos:
            if arduino is not None:
                arduino.set_pwm(pwm)
            try:
                cam.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
                cam.set(cv2.CAP_PROP_CONTRAST, float(CONTRAST))
                cam.set(cv2.CAP_PROP_SATURATION, float(SAT))
            except Exception:
                pass
            time.sleep(SETTLE_SECONDS)
            if focus_locked is not None:
                best_f = focus_locked
                print("  e%d b%d: focus DIKUNCI %d (dari sweep 2, 10L)"
                      % (exposure, pwm, best_f), flush=True)
            else:
                best_f, best_s = find_focus(cam, args.focus_center,
                                            args.focus_window)
                if best_f is None:
                    print("  e%d b%d: FOCUS GAGAL dicari — lewati setting ini"
                          % (exposure, pwm), flush=True)
                    continue
                print("  e%d b%d: focus ketemu %d (sharp %.0f, peak-find)"
                      % (exposure, pwm, best_f, best_s), flush=True)
            try:
                cam.set(cv2.CAP_PROP_FOCUS, float(best_f))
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
                    print("  e%d b%d r%d: GAGAL baca frame"
                          % (exposure, pwm, rep), flush=True)
                    continue
                try:
                    import numpy as np
                    mean = float(np.mean(cv2.cvtColor(
                        fr, cv2.COLOR_BGR2GRAY)))
                except Exception:
                    mean = -1.0
                nama = ("%s_e%d_b%d_f%d_r%d.png"
                        % (args.prefix, exposure, pwm, best_f, rep))
                path = os.path.join(args.photo_dir, nama)
                cv2.imwrite(path, fr)
                n_ok += 1
                flag = ""
                if mean < 10:
                    n_hitam += 1
                    flag = "  <-- FRAME HITAM! (mean %.1f) cek program lain / lampu" % mean
                print("  e%d b%d r%d: %s (gray-mean %.1f)%s"
                      % (exposure, pwm, rep, nama, mean, flag), flush=True)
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
        if not args.no_measure:
            print("Tidak ada foto, pengukuran dilewati.")
        return 0
    # Langsung ukur — satu perintah, tidak perlu jalankan measure_eda.py
    # terpisah (Eril: jangan pisah, jangan dua kali urus).
    return measure_and_summarize(args)


def measure_and_summarize(args):
    """Jalankan measure_eda.py di folder foto barusan (subprocess),
    lalu print ringkasan lolos per foto dan per setting. Kembalikan
    0 bila ukur selesai (berapa pun hasilnya), 1 bila ukur gagal jalan."""
    import subprocess
    script_dir = os.path.dirname(os.path.abspath(__file__))
    measure_py = os.path.join(script_dir, "measure_eda.py")
    out_csv = os.path.join(args.photo_dir, "eda_measurements.csv")
    print("\n--- MENGUKUR (otomatis, mm/px %.5f) ---" % args.mm_px, flush=True)
    if not os.path.isfile(measure_py):
        print("GAGAL ukur: measure_eda.py tidak ketemu di %s" % script_dir)
        print("Ukur manual: python measure_eda.py %s --mm-px %.5f"
              % (args.photo_dir, args.mm_px))
        return 1
    cmd = [sys.executable, measure_py, args.photo_dir,
           "--mm-px", str(args.mm_px), "--output", out_csv]
    try:
        proc = subprocess.run(cmd, capture_output=False, text=True)
    except Exception as exc:
        print("GAGAL jalankan measure_eda.py: %s" % exc)
        print("Ukur manual: python measure_eda.py %s --mm-px %.5f"
              % (args.photo_dir, args.mm_px))
        return 1
    if proc.returncode != 0:
        print("measure_eda.py berhenti dengan kode %d — cek pesan di atas."
              % proc.returncode)
        return 1
    # Cari CSV hasil (measure_eda.py menambah stempel waktu bila file
    # sudah ada; ambil yang terbaru di folder foto).
    csv_path = _newest_measure_csv(args.photo_dir, out_csv)
    if csv_path is None:
        print("Ukur selesai tapi CSV hasil tidak ketemu di %s"
              % args.photo_dir)
        return 1
    print("\nHasil ukur: %s" % csv_path)
    _print_measure_summary(csv_path)
    return 0


def _newest_measure_csv(photo_dir, wanted):
    """CSV hasil measure_eda.py (yang diminta, atau eda_measurements_*
    terbaru di folder foto)."""
    import glob
    cands = []
    if os.path.isfile(wanted):
        cands.append(wanted)
    cands.extend(glob.glob(os.path.join(photo_dir, "eda_measurements_*.csv")))
    if not cands:
        return None
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def _print_measure_summary(csv_path):
    """Ringkasan lolos per foto + per setting dari CSV measure_eda.py.
    Hanya pakai kolom err_mic_otsu_wplat_mm + gt_mm (MIC, GT VMS)."""
    try:
        import csv as _csv
    except Exception:
        return
    try:
        rows = list(_csv.DictReader(open(csv_path, newline="",
                                         encoding="utf-8")))
    except Exception as exc:
        print("Tidak bisa baca CSV hasil: %s" % exc)
        return
    if not rows:
        print("CSV hasil kosong.")
        return

    def _tol(gt):
        return 0.05 if gt < 5 else (0.10 if gt < 10 else 0.20)

    per_photo = {}
    per_setting = {}
    for r in rows:
        try:
            err = float(r.get("err_mic_otsu_wplat_mm") or "nan")
            gt = float(r.get("gt_mm") or "nan")
        except (TypeError, ValueError):
            continue
        if err != err or gt != gt:  # NaN
            continue
        ok = abs(err) <= _tol(gt)
        f = r.get("photo_file", "?")
        d = per_photo.setdefault(f, [0, 0])
        d[0] += 1 if ok else 0
        d[1] += 1
        # Setting dari nama file: rep10l_e-2_b16_f448_r1.png
        import re as _re
        m = _re.search(r"_e(-?\d+)_b(\d+)_f(\d+)_", f)
        key = ("e%s/b%s/f%s" % m.groups()) if m else "?"
        s = per_setting.setdefault(key, [0, 0, 0])
        s[0] += 1 if ok else 0
        s[1] += 1
        s[2] += abs(err)
    print("\n=== HASIL REPEATABILITY 10L (MIC, GT VMS) ===")
    for f in sorted(per_photo):
        lolos, n = per_photo[f]
        print("  %s: %d/%d" % (f, lolos, n))
    print("--- per setting ---")
    for k in sorted(per_setting):
        lolos, n, mae_sum = per_setting[k]
        n_foto = max(1, n // 11)
        print("  %s: %d/%d lubang lolos (%d foto, MAE %.3f)"
              % (k, lolos, n, n_foto, mae_sum / max(1, n)))
    total_lolos = sum(v[0] for v in per_photo.values())
    total_n = sum(v[1] for v in per_photo.values())
    n_11 = sum(1 for v in per_photo.values() if v[0] == 11 and v[1] == 11)
    print("TOTAL: %d/%d lubang lolos, %d/%d foto 11/11"
          % (total_lolos, total_n, n_11, len(per_photo)))


if __name__ == "__main__":
    sys.exit(main())
