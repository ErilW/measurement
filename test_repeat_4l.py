"""Tes repeatability setting yang DIKUNCI di 4L — exposure + PWM + focus FIXED.

Eril: kunci satu setting (yang benar-benar 11/11, atau yang paling dekat)
dan tes repeatability langsung lewat kamera. Dua setting terbaik sweep v3
4L (tidak ada yang 11/11 — yang terbaik cuma 10/11 dan 28/33):
  (-3, 32, 492)   agregat terbaik: 28/33, MAE 0,098 (3 foto)
  (-3, 16, 504)   foto tunggal terbaik: 10/11, MAE 0,094 (1 foto)
Focus DIKUNCI (tidak di-peak-find) karena nilai ini SUDAH dari sweep 4L.
Kalau combo tidak diberi focus (cuma exposure,PWM), focus dicari lagi
(peak-find 3 level di sekitar --focus-center) seperti sebelumnya.
Sat 0, contrast 33. Resolusi bisa dipilih (--resolution 4K/1080/720/2K,
default 4K). mm/px TIDAK dipakai di sini (cuma motret); waktu ngukur
nanti pakai: python measure_eda.py D:/repeat_4l --mm-px 0.09083
(atau --mm-px sesuai resolusi bila ukur per resolusi — measure_eda
men-scale otomatis dari nilai 4K).

Pakai:
  python test_repeat_4l.py --dry-run
  python test_repeat_4l.py                       (2 setting x 5 ulang = 10 foto)
  python test_repeat_4l.py --repeats 3 --photo-dir D:/repeat_4l
  python test_repeat_4l.py --combos "-3,32,492"  (cuma 1 setting)
  python test_repeat_4l.py --combos "-2,16"      (tanpa focus -> peak-find)
  python test_repeat_4l.py --resolution 720      (uji di 720p)
  python test_repeat_4l.py --no-arduino          (tanpa kontrol lampu)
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
FOCUS_4L = 488
FOCUS_MIN = 0
FOCUS_MAX = 1000
FOCUS_WINDOW = 100
SAT = 0
CONTRAST = 33
# Dua setting terbaik sweep v3 4L (focus dikunci, sudah nilai 4L).
DEFAULT_COMBOS = [(-3, 32, 492), (-3, 16, 504)]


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
        description="Tes repeatability setting yang DIKUNCI di 4L.")
    ap.add_argument("--photo-dir", default="D:/repeat_4l",
                    help="folder output foto (default D:/repeat_4l)")
    ap.add_argument("--repeats", type=int, default=5,
                    help="berapa foto per setting (default 5)")
    ap.add_argument("--resolution", default="4K",
                    choices=list(RESOLUTIONS),
                    help="resolusi foto (default 4K)")
    ap.add_argument("--focus-center", type=int, default=FOCUS_4L,
                    help="pusat pencarian focus bila combo tanpa focus "
                         "(default 488)")
    ap.add_argument("--focus-window", type=int, default=FOCUS_WINDOW,
                    help="jendela pencarian focus di sekitar center (default +-100)")
    ap.add_argument("--combos", default=None,
                    help="daftar combo 'exposure,PWM[,focus]' dipisah ';', "
                         "misal \"-3,32,492;-3,16,504\" (default 2 setting "
                         "terbaik sweep v3 4L, focus dikunci)")
    ap.add_argument("--arduino-port", default=ARDUINO_PORT)
    ap.add_argument("--no-arduino", action="store_true",
                    help="tanpa kontrol lampu (PWM tidak diubah)")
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
    print("REPEATABILITY 4L — setting DIKUNCI (focus fixed, bukan peak-find)")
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
                print("  e%d b%d: focus DIKUNCI %d (dari sweep v3 4L)"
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
                nama = ("rep4l_e%d_b%d_f%d_r%d.png"
                        % (exposure, pwm, best_f, rep))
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
    print("Langkah berikut (ukur):")
    print("  python measure_eda.py %s --mm-px 0.09083"
          % args.photo_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
