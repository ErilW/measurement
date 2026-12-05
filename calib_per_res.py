#!/usr/bin/env python3
"""Tangkap foto kalibrasi papan catur per resolusi (interaktif).

Alat untuk membuktikan apakah mm/px berubah antar resolusi: Eril foto
papan catur di ketinggian 4L pada 2 level resolusi (default 4K dan 720p),
lalu bandingkan mm/px-nya dengan calib.py.

  python calib_per_res.py
  python calib_per_res.py --resolutions 4K,720 --pwm 192
  python calib_per_res.py --output-dir D:/calib_4l --no-arduino

Jendela preview live menampilkan resolusi aktif, PWM Arduino, focus,
exposure, contrast, saturation, mode CALIB, dan jumlah foto yang sudah
ditangkap. Foto disimpan sebagai calib_<RESTAG>_<n>.png, misal
calib_4K_001.png dan calib_720_001.png.

TOMBOL:
  SPACE      = tangkap foto (simpan PNG)
  R          = ganti resolusi (toggle antar level di --resolutions)
  C / klik tombol CALIB = toggle mode CALIB on/off (default ON)
  Up / +     = naikkan PWM Arduino 16 (clamp 0-255)
  Down / -   = turunkan PWM Arduino 16 (clamp 0-255)
  P          = print semua setting aktif ke terminal
  Q / Esc    = keluar (tutup kamera + serial dengan rapi)

Mode CALIB on  -> foto disimpan sebagai calib_<TAG>_<n>.png.
Mode CALIB off -> foto disimpan sebagai shot_<TAG>_<n>.png (foto tes,
tidak masuk set kalibrasi).

Pola kamera + Arduino SAMA seperti sweep_capture.py: DirectShow
(CAP_DSHOW), YUY2, exposure manual (CAP_PROP_AUTO_EXPOSURE 0.25),
Arduino COM6 baud 9600, kirim PWM + newline, 0.5 detik settle.
Setting kamera dibaca dari camera_config.json (di folder script atau
folder kerja saat ini) dan bisa di-override dengan flag CLI.

Hanya butuh cv2 + numpy + pyserial + argparse + json. Tanpa
dependensi baru. Jalan di laptop Windows Eril (D:\\skripsi).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Konstanta (SAMA seperti sweep_capture.py)
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
RESOLUTIONS = [(3840, 2160, "4K"), (2560, 1440, "2K"),
               (1920, 1080, "1080"), (1280, 720, "720")]
RESOLUTION_BY_TAG = {tag.upper(): (w, h, tag) for w, h, tag in RESOLUTIONS}
DISCARD_FRAMES = 5
SETTLE_SECONDS = 0.3
BLACK_GRAY_MEAN = 10.0  # di bawah ini frame dianggap hitam
PWM_STEP = 16
PWM_DEFAULT = 192  # sama seperti sweep yang sedang jalan (5 Des 2026)

# Default setting kamera bila tidak ada camera_config.json dan tidak ada
# flag CLI. focus 450 = FOCUS_CENTER sweep; exposure -7, contrast 33,
# saturation 0 = setting terbaik EDA v1.
FOCUS_DEFAULT = 450
EXPOSURE_DEFAULT = -7
CONTRAST_DEFAULT = 33
SATURATION_DEFAULT = 0

ARDUINO_PORT = "COM6"
ARDUINO_BAUD = 9600
ARDUINO_SETTLE_SECONDS = 0.5

CONFIG_FILE = "camera_config.json"
PREVIEW_MAX_WIDTH = 1280


def default_output_dir():
    """D:/calib_4l di Windows (bila drive D: ada), ./calib_4l bila tidak."""
    if os.path.isdir("D:/"):
        return "D:/calib_4l"
    return "./calib_4l"


def parse_resolutions(value):
    """Ubah --resolutions (misal "4K,720") jadi daftar (lebar, tinggi, tag).
    Case-insensitive; tag tidak dikenal -> ValueError. None/kosong ->
    semua 4 resolusi."""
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
    seen, dedup = set(), []
    for item in out:
        if item[2] not in seen:
            seen.add(item[2])
            dedup.append(item)
    return dedup


def _pick(cfg, *keys):
    """Ambil nilai dari dict config, coba beberapa kemungkinan nama key."""
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return None


def load_camera_config():
    """Baca camera_config.json (folder script dulu, lalu folder kerja).
    Kembalikan dict kosong bila tidak ada / tidak bisa dibaca."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, CONFIG_FILE),
                 os.path.join(os.getcwd(), CONFIG_FILE)):
        try:
            with open(path, encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict):
                print("camera_config.json dibaca: %s" % path, flush=True)
                return cfg
        except (OSError, ValueError):
            continue
    print("camera_config.json tidak ditemukan — pakai default/flag CLI.",
          flush=True)
    return {}


# ---------------------------------------------------------------------------
# Arduino (pola SAMA seperti sweep_capture.py::ArduinoLamp)
# ---------------------------------------------------------------------------
class ArduinoError(Exception):
    """Error komunikasi Arduino."""


class ArduinoLamp:
    """Kontrol lampu backlight 24V lewat Arduino (serial, PWM 0-255).

    Protokol SAMA dengan sketch Arduino Eril: kirim angka PWM 0-255 +
    newline; sketch membaca dengan readStringUntil('\\n') lalu
    analogWrite(9, nilai). Baud HARUS sama dengan Serial.begin() di
    sketch (default 9600)."""

    def __init__(self, port=ARDUINO_PORT, baud=ARDUINO_BAUD,
                 settle_seconds=ARDUINO_SETTLE_SECONDS):
        self.port = port
        self.baud = baud
        self.settle_seconds = settle_seconds
        self.ser = None
        self.current = None

    def open(self):
        """Buka port serial. Lempar ArduinoError bila gagal."""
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
        # Arduino reset saat port serial dibuka; beri waktu boot.
        time.sleep(2.0)
        self.current = None

    def set_pwm(self, level):
        """Kirim PWM 0-255 + newline, tunggu lampu settle. Lempar
        ArduinoError bila tulis gagal. Level yang sama tidak dikirim
        ulang."""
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


# ---------------------------------------------------------------------------
# Kamera (pola SAMA seperti sweep_capture.py)
# ---------------------------------------------------------------------------
def open_camera(index):
    """Buka kamera DirectShow. Kembalikan cam, atau None bila gagal."""
    cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cam.isOpened():
        return None
    try:
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
        cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual exposure
    except Exception:
        pass
    return cam


def set_camera_resolution(cam, width, height):
    """Set lebar/tinggi kamera, buang frame, baca balik ukuran aktual.
    Kembalikan (ok, w_aktual, h_aktual)."""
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


def apply_camera_settings(cam, focus, exposure, contrast, saturation):
    """Set focus/exposure/contrast/saturation, buang frame, baca balik.
    Kembalikan dict readback (None bila gagal dibaca)."""
    readbacks = {"focus": None, "exposure": None,
                 "contrast": None, "saturation": None}
    try:
        cam.set(cv2.CAP_PROP_EXPOSURE, float(exposure))
        cam.set(cv2.CAP_PROP_FOCUS, float(focus))
        cam.set(cv2.CAP_PROP_SATURATION, float(saturation))
        cam.set(cv2.CAP_PROP_CONTRAST, float(contrast))
        readbacks["exposure"] = cam.get(cv2.CAP_PROP_EXPOSURE)
        readbacks["focus"] = cam.get(cv2.CAP_PROP_FOCUS)
        readbacks["saturation"] = cam.get(cv2.CAP_PROP_SATURATION)
        readbacks["contrast"] = cam.get(cv2.CAP_PROP_CONTRAST)
        time.sleep(SETTLE_SECONDS)
        for _ in range(DISCARD_FRAMES):
            try:
                cam.read()
            except Exception:
                pass
    except Exception as exc:
        print("PERINGATAN: gagal set parameter kamera: %s" % exc, flush=True)
    return readbacks


# ---------------------------------------------------------------------------
# Penamaan file (tidak pernah menimpa)
# ---------------------------------------------------------------------------
def next_index(output_dir, prefix, tag):
    """Nomor berikutnya untuk <prefix>_<TAG>_NNN.png di output_dir.
    Scan file yang sudah ada, ambil max + 1 (1 bila belum ada)."""
    best = 0
    try:
        names = os.listdir(output_dir)
    except OSError:
        return 1
    head = "%s_%s_" % (prefix, tag)
    for name in names:
        if not name.startswith(head) or not name.lower().endswith(".png"):
            continue
        num = name[len(head):-4]
        if num.isdigit():
            best = max(best, int(num))
    return best + 1


def capture_filename(output_dir, prefix, tag):
    """Path lengkap file berikutnya, misal D:/calib_4l/calib_4K_001.png."""
    n = next_index(output_dir, prefix, tag)
    return os.path.join(output_dir, "%s_%s_%03d.png" % (prefix, tag, n)), n


# ---------------------------------------------------------------------------
# Overlay + tombol CALIB
# ---------------------------------------------------------------------------
class Overlay:
    """Gambar overlay di frame preview (yang sudah diperkecil untuk
    layar). Tombol CALIB digambar di kanan atas; rect-nya disimpan
    dalam koordinat frame tampil supaya klik mouse bisa dicek."""

    def __init__(self):
        self.calib_rect = (0, 0, 0, 0)  # x, y, w, h (koordinat tampil)

    def draw(self, disp, state):
        """disp: frame tampil (BGR). state: dict berisi nilai-nilai aktif.
        Kembalikan disp yang sudah digambar."""
        h, w = disp.shape[:2]
        # Panel atas (semi-transparan gelap).
        panel = disp.copy()
        cv2.rectangle(panel, (0, 0), (w, 96), (0, 0, 0), -1)
        cv2.addWeighted(panel, 0.55, disp, 0.45, 0, disp)
        y = 24
        cv2.putText(disp, "CALIB PER RES  |  %s %dx%d" % (
            state["res_tag"], state["res_w"], state["res_h"]),
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y = 50
        cv2.putText(disp, "PWM %d  focus %s  exp %s  contrast %s  sat %s" % (
            state["pwm"], state["focus"], state["exposure"],
            state["contrast"], state["saturation"]),
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        y = 76
        mode_txt = "CALIB: ON" if state["calib_on"] else "CALIB: OFF"
        mode_col = (0, 255, 0) if state["calib_on"] else (0, 165, 255)
        cv2.putText(disp, "%s  |  foto: %d (res ini: %d)" % (
            mode_txt, state["total"], state["per_res"]),
            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_col, 2)
        # Tombol CALIB (kanan atas).
        bx, by, bw, bh = w - 210, 10, 200, 40
        self.calib_rect = (bx, by, bw, bh)
        col = (0, 200, 0) if state["calib_on"] else (0, 0, 200)
        cv2.rectangle(disp, (bx, by), (bx + bw, by + bh), col, -1)
        cv2.rectangle(disp, (bx, by), (bx + bw, by + bh),
                      (255, 255, 255), 2)
        cv2.putText(disp, "CALIB: %s" % ("ON" if state["calib_on"] else "OFF"),
                    (bx + 18, by + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        # Peringatan frame hitam.
        if state.get("black_frame"):
            cv2.putText(disp, "FRAME HITAM (mean < 10) — cek lampu/kamera",
                        (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
        # Bantuan tombol di bawah.
        cv2.putText(disp,
                    "SPACE=capture  R=resolusi  C=CALIB  +/-=PWM  P=print  Q=keluar",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        return disp

    def inside_calib_button(self, x, y):
        """True bila titik (x, y) di dalam tombol CALIB."""
        bx, by, bw, bh = self.calib_rect
        return bx <= x <= bx + bw and by <= y <= by + bh


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(
        description="Tangkap foto kalibrasi papan catur per resolusi "
                    "(interaktif, preview live). Default 2 level: 4K dan 720p.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Contoh:\n"
               "  python calib_per_res.py\n"
               "  python calib_per_res.py --resolutions 4K,720 --pwm 192\n"
               "  python calib_per_res.py --output-dir D:/calib_4l --no-arduino\n"
               "  python calib_per_res.py --dry-run   (cek argumen tanpa buka kamera)\n"
               "\nTombol: SPACE=capture, R=ganti resolusi, C=toggle CALIB,\n"
               "Up/Down atau +/- = PWM Arduino, P=print setting, Q/Esc=keluar.")
    ap.add_argument("--resolutions", default="4K,720",
                    help="level resolusi, dipisah koma (default: 4K,720; "
                         "yang dikenal: 4K, 2K, 1080, 720)")
    ap.add_argument("--output-dir", default=None,
                    help="folder foto (default: D:/calib_4l bila drive D: "
                         "ada, ./calib_4l bila tidak)")
    ap.add_argument("--camera-index", type=int, default=CAMERA_INDEX,
                    help="index kamera (default 0)")
    ap.add_argument("--focus", type=int, default=None,
                    help="focus (override camera_config.json)")
    ap.add_argument("--exposure", type=int, default=None,
                    help="exposure DirectShow (override camera_config.json)")
    ap.add_argument("--contrast", type=int, default=None,
                    help="contrast (override camera_config.json)")
    ap.add_argument("--saturation", type=int, default=None,
                    help="saturation (override camera_config.json)")
    ap.add_argument("--arduino-port", default=ARDUINO_PORT,
                    help="port serial Arduino (default COM6)")
    ap.add_argument("--arduino-baud", type=int, default=ARDUINO_BAUD,
                    help="baud serial Arduino (default 9600)")
    ap.add_argument("--pwm", type=int, default=PWM_DEFAULT,
                    help="PWM awal lampu (default 192, 0-255)")
    ap.add_argument("--no-arduino", action="store_true",
                    help="jalan tanpa Arduino (lampu tidak dikontrol)")
    ap.add_argument("--dry-run", action="store_true",
                    help="hanya validasi argumen + print setting, "
                         "tanpa buka kamera/Arduino")
    return ap


def print_settings(state):
    """Print semua setting aktif ke terminal."""
    print("=" * 60, flush=True)
    print("SETTING AKTIF", flush=True)
    print("=" * 60, flush=True)
    print("  resolusi aktif : %s (%dx%d)" % (
        state["res_tag"], state["res_w"], state["res_h"]), flush=True)
    print("  level resolusi : %s" % ", ".join(
        "%s (%dx%d)" % (t, w, h) for w, h, t in state["res_list"]),
        flush=True)
    print("  output dir     : %s" % state["output_dir"], flush=True)
    print("  mode CALIB     : %s" % ("ON" if state["calib_on"] else "OFF"),
          flush=True)
    print("  PWM Arduino    : %s" % (
        state["pwm"] if state["arduino_ok"] else "TIDAK ADA (tanpa Arduino)"),
        flush=True)
    print("  focus          : %s" % state["focus"], flush=True)
    print("  exposure       : %s" % state["exposure"], flush=True)
    print("  contrast       : %s" % state["contrast"], flush=True)
    print("  saturation     : %s" % state["saturation"], flush=True)
    print("  foto ditangkap : %d (res ini: %d)" % (
        state["total"], state["per_res"]), flush=True)
    print("=" * 60, flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)

    # --- validasi argumen (jalan juga di --dry-run) ---
    try:
        res_list = parse_resolutions(args.resolutions)
    except ValueError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    if not 0 <= args.pwm <= 255:
        print("ERROR: --pwm harus 0-255, dapat %r" % args.pwm,
              file=sys.stderr)
        return 2
    output_dir = args.output_dir or default_output_dir()
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as exc:
        print("PERINGATAN: tidak bisa buat %s: %s — pakai ./calib_4l"
              % (output_dir, exc), flush=True)
        output_dir = "./calib_4l"
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as exc2:
            print("ERROR: tidak bisa buat folder output: %s" % exc2,
                  file=sys.stderr)
            return 2

    # --- setting kamera: camera_config.json, lalu flag CLI menang ---
    cfg = {} if args.dry_run else load_camera_config()
    focus = (args.focus if args.focus is not None
             else _pick(cfg, "focus", "Focus", "FOCUS"))
    exposure = (args.exposure if args.exposure is not None
                else _pick(cfg, "exposure", "Exposure", "EXPOSURE"))
    contrast = (args.contrast if args.contrast is not None
                else _pick(cfg, "contrast", "Contrast", "CONTRAST"))
    saturation = (args.saturation if args.saturation is not None
                  else _pick(cfg, "saturation", "Saturation", "SATURATION"))
    focus = int(focus) if focus is not None else FOCUS_DEFAULT
    exposure = int(exposure) if exposure is not None else EXPOSURE_DEFAULT
    contrast = int(contrast) if contrast is not None else CONTRAST_DEFAULT
    saturation = (int(saturation) if saturation is not None
                  else SATURATION_DEFAULT)

    state = {
        "res_list": res_list,
        "res_idx": 0,
        "res_w": res_list[0][0],
        "res_h": res_list[0][1],
        "res_tag": res_list[0][2],
        "output_dir": os.path.abspath(output_dir),
        "calib_on": True,  # default ON — ini alat kalibrasi
        "pwm": int(args.pwm),
        "arduino_ok": False,
        "focus": focus,
        "exposure": exposure,
        "contrast": contrast,
        "saturation": saturation,
        "total": 0,
        "per_res": 0,
        "black_frame": False,
    }
    print_settings(state)

    if args.dry_run:
        print("--dry-run: argumen valid, kamera/Arduino tidak dibuka.",
              flush=True)
        return 0

    # --- Arduino (gagal -> lanjut tanpa Arduino, JANGAN crash) ---
    lamp = None
    if not args.no_arduino:
        lamp = ArduinoLamp(port=args.arduino_port, baud=args.arduino_baud)
        try:
            lamp.open()
            lamp.set_pwm(state["pwm"])
            state["arduino_ok"] = True
            print("Arduino OK: %s baud %d, PWM awal %d" % (
                args.arduino_port, args.arduino_baud, state["pwm"]),
                flush=True)
        except ArduinoError as exc:
            print("PERINGATAN Arduino: %s" % exc, flush=True)
            print("Lanjut TANPA Arduino — lampu tidak dikontrol "
                  "(pakai --no-arduino untuk menghilangkan peringatan ini).",
                  flush=True)
            lamp = None
    else:
        print("Tanpa Arduino (--no-arduino).", flush=True)

    # --- Kamera (gagal -> exit 1 dengan pesan jelas) ---
    cam = open_camera(args.camera_index)
    if cam is None:
        print("ERROR: tidak bisa membuka kamera index %d — cek kabel USB, "
              "cek tidak ada program lain yang memakai kamera, lalu coba lagi."
              % args.camera_index, file=sys.stderr)
        if lamp is not None:
            lamp.close()
        return 1
    ok, w_act, h_act = set_camera_resolution(
        cam, state["res_w"], state["res_h"])
    if not ok:
        print("PERINGATAN: kamera menolak resolusi %s (%dx%d), aktual %dx%d "
              "— lanjut dengan resolusi aktual." % (
                  state["res_tag"], state["res_w"], state["res_h"],
                  w_act, h_act), flush=True)
        state["res_w"], state["res_h"] = w_act, h_act
    readbacks = apply_camera_settings(
        cam, focus, exposure, contrast, saturation)
    print("Kamera OK: %dx%d  focus=%s exp=%s contrast=%s sat=%s" % (
        state["res_w"], state["res_h"], readbacks["focus"],
        readbacks["exposure"], readbacks["contrast"],
        readbacks["saturation"]), flush=True)

    # --- Jendela preview + tombol CALIB ---
    window = "Calib per-res — SPACE=capture, R=resolusi, C=CALIB, Q=keluar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    overlay = Overlay()

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and overlay.inside_calib_button(x, y):
            state["calib_on"] = not state["calib_on"]
            print("Mode CALIB: %s" % ("ON" if state["calib_on"] else "OFF"),
                  flush=True)

    cv2.setMouseCallback(window, on_mouse)

    print()
    print("Preview jalan. SPACE=capture, R=ganti resolusi, C/klik=CALIB, "
          "+/-=PWM, P=print, Q=keluar.", flush=True)

    last_frame = None
    try:
        while True:
            try:
                ok, frame = cam.read()
            except Exception as exc:
                print("PERINGATAN: cam.read() gagal: %s" % exc, flush=True)
                ok, frame = False, None
            if not ok or frame is None:
                # Jangan crash karena satu frame gagal; coba lagi.
                time.sleep(0.05)
                continue
            last_frame = frame
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                state["black_frame"] = float(gray.mean()) < BLACK_GRAY_MEAN
            except Exception:
                state["black_frame"] = False
            # Perkecil untuk layar (frame asli tetap dipakai saat capture).
            fh, fw = frame.shape[:2]
            scale = min(1.0, PREVIEW_MAX_WIDTH / float(fw))
            if scale < 1.0:
                disp = cv2.resize(frame, (int(fw * scale), int(fh * scale)),
                                  interpolation=cv2.INTER_AREA)
            else:
                disp = frame.copy()
            disp = overlay.draw(disp, state)
            cv2.imshow(window, disp)
            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # Q / Esc
                print("Keluar.", flush=True)
                break
            if key in (ord("c"), ord("C")):  # toggle CALIB
                state["calib_on"] = not state["calib_on"]
                print("Mode CALIB: %s" % ("ON" if state["calib_on"] else "OFF"),
                      flush=True)
            elif key in (ord("r"), ord("R")):  # ganti resolusi
                prev_idx = state["res_idx"]
                prev_w, prev_h, prev_tag = res_list[prev_idx]
                new_idx = (prev_idx + 1) % len(res_list)
                nw, nh, ntag = res_list[new_idx]
                ok2, w2, h2 = set_camera_resolution(cam, nw, nh)
                if not ok2:
                    print("PERINGATAN: kamera menolak resolusi %s (%dx%d), "
                          "aktual %dx%d — tetap di %s." % (
                              ntag, nw, nh, w2, h2, prev_tag), flush=True)
                    # Kembalikan resolusi sebelumnya.
                    set_camera_resolution(cam, prev_w, prev_h)
                    apply_camera_settings(cam, focus, exposure, contrast,
                                          saturation)
                    continue
                state["res_idx"] = new_idx
                state["res_w"], state["res_h"], state["res_tag"] = nw, nh, ntag
                state["per_res"] = 0
                apply_camera_settings(cam, focus, exposure, contrast,
                                      saturation)
                print("Resolusi -> %s (%dx%d)" % (ntag, nw, nh), flush=True)
            elif key == 32:  # SPACE = capture
                prefix = "calib" if state["calib_on"] else "shot"
                try:
                    ok_f, fresh = cam.read()
                    shot = fresh if (ok_f and fresh is not None) else last_frame
                    if shot is None:
                        print("GAGAL capture: tidak ada frame.", flush=True)
                        continue
                    path, n = capture_filename(output_dir, prefix,
                                               state["res_tag"])
                    if cv2.imwrite(path, shot):
                        state["total"] += 1
                        state["per_res"] += 1
                        print("Tersimpan: %s (%dx%d, %s)" % (
                            path, shot.shape[1], shot.shape[0], prefix),
                            flush=True)
                    else:
                        print("GAGAL simpan: %s" % path, flush=True)
                except Exception as exc:
                    print("GAGAL capture: %s" % exc, flush=True)
            elif key in (82, ord("+"), ord("=")):  # Up / +
                state["pwm"] = min(255, state["pwm"] + PWM_STEP)
                _send_pwm(lamp, state)
            elif key in (84, ord("-"), ord("_")):  # Down / -
                state["pwm"] = max(0, state["pwm"] - PWM_STEP)
                _send_pwm(lamp, state)
            elif key in (ord("p"), ord("P")):  # print setting
                print_settings(state)
    finally:
        try:
            cam.release()
        except Exception:
            pass
        if lamp is not None:
            lamp.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    print("Foto ditangkap: %d (folder %s)" % (state["total"], output_dir),
          flush=True)
    return 0


def _send_pwm(lamp, state):
    """Kirim PWM baru ke Arduino (bila ada); gagal -> peringatan saja."""
    print("PWM -> %d" % state["pwm"], flush=True)
    if lamp is None:
        return
    try:
        lamp.set_pwm(state["pwm"])
    except ArduinoError as exc:
        print("PERINGATAN Arduino: %s (PWM di layar tetap %d, "
              "lampu belum tentu berubah)" % (exc, state["pwm"]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
