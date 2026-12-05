#!/usr/bin/env python3
"""Tangkap foto kalibrasi papan catur per resolusi (interaktif).

Alat untuk membuktikan apakah mm/px berubah antar resolusi: Eril foto
papan catur di ketinggian 4L pada 2 level resolusi (default 4K dan 720p),
lalu bandingkan mm/px-nya dengan calib.py.

  python calib_per_res.py
  python calib_per_res.py --resolutions 4K,720 --pwm 192
  python calib_per_res.py --output-dir D:/calib_4l --no-arduino
  python calib_per_res.py --no-tkinter   (tanpa popup, keyboard saja)

Jendela preview live menampilkan resolusi aktif, PWM Arduino, focus,
exposure, contrast, saturation, mode CALIB, jumlah foto yang sudah
ditangkap, dan KETAJAMAN live (sharp = variansi Laplacian pada preview;
makin besar makin tajam). Foto disimpan sebagai calib_<RESTAG>_<n>.png,
misal calib_4K_001.png dan calib_720_001.png.

KONSEP KALIBRASI (penting):
  - KETAJAMAN: foto papan catur harus TAJAM supaya sudut terdeteksi
    presisi dan mm/px akurat. Tekan A untuk autofocus (sweep focus cari
    yang paling tajam, ~15 detik), lalu capture. Atau geser slider focus
    sampai angka sharp di preview paling besar.
  - BIDANG: taruh kertas catur DI ATAS plat (bidang sama dengan permukaan
    plat), BUKAN di meja di samping plat. Selisih tinggi 2 mm (tebal
    plat) = error skala 0,7% di 4L (~0,10 mm pada lubang 14 mm).
  - CAHAYA: untuk uji apakah mm/px berubah sama cahaya, foto papan
    catur yang sama di beberapa level PWM (focus + tinggi SAMA), lalu
    jalankan calib.py di foldernya — calib.py melaporkan mm/px +
    sharpness + gray-mean per foto, jadi kelihatan kalau mm/px ikut
    berubah sama cahaya.

Popup setting tkinter (window terpisah "Setting — Calib per-res") berisi
slider Focus / Exposure / Contrast / Saturation / PWM Arduino, pilihan
resolusi, toggle CALIB, tombol Capture, dan label folder + jumlah foto.
Semua kontrol popup mengubah state yang sama dengan keyboard dan langsung
berlaku (live apply; slider kamera/Arduino di-debounce 150 ms supaya tidak
membanjiri kamera saat digeser). Menutup popup (tombol X) = keluar dengan
rapi, sama seperti Q. Flag --no-tkinter menonaktifkan popup (keyboard
saja); bila tkinter tidak tersedia, program lanjut tanpa popup.

TOMBOL:
  SPACE      = tangkap foto (simpan PNG)
  A          = autofocus (sweep focus cari yang paling tajam, ~15 detik)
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

try:
    import tkinter as tk
    TK_AVAILABLE = True
except ImportError:
    tk = None  # type: ignore
    TK_AVAILABLE = False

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

# Rentang slider popup setting tkinter (konsisten dengan nilai yang sudah
# dipakai: focus 0-1000 default 450, exposure -13..0 default -7,
# contrast/saturation 0-255 default 33/0, PWM 0-255 default 192).
FOCUS_MIN, FOCUS_MAX = 0, 1000
EXPOSURE_MIN, EXPOSURE_MAX = -13, 0
CONTRAST_MIN, CONTRAST_MAX = 0, 255
SATURATION_MIN, SATURATION_MAX = 0, 255
PWM_MIN, PWM_MAX = 0, 255
SLIDER_DEBOUNCE_MS = 150  # tunda apply kamera/Arduino saat slider digeser

ARDUINO_PORT = "COM6"
ARDUINO_BAUD = 9600
ARDUINO_SETTLE_SECONDS = 0.5

CONFIG_FILE = "camera_config.json"
PREVIEW_WIDTH_DEFAULT = 1280  # lebar preview default; bisa diubah --preview-width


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


def sharpness(frame):
    """Ketajaman frame: variansi Laplacian pada grayscale (makin besar
    makin tajam). Dipakai untuk tampilan live dan autofocus.

    Nilai ini tergantung ukuran frame: preview 1280 lebar memberi angka
    jauh lebih besar daripada full 4K untuk foto yang sama (mis. foto
    kalibrasi 10L yang bagus: ~60 di 4K, ~600 di preview 1280). Jadi yang
    penting adalah PERBANDINGAN pada ukuran preview yang sama (focus mana
    yang paling tajam), bukan angka absolutnya. Blur berat bikin nilai
    jatuh puluhan kali lipat, jadi puncak focus tajam terlihat jelas.
    """
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    except Exception:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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
        # Panel atas: rectangle solid (tanpa blend). Dulu pakai
        # cv2.addWeighted (blend full-frame tiap frame) — mahal dan tidak
        # perlu, karena panel ini menutupi area yang sama setiap frame.
        cv2.rectangle(disp, (0, 0), (w, 96), (0, 0, 0), -1)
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
        # Ketajaman live (variansi Laplacian pada frame preview). Makin
        # besar makin tajam; yang penting perbandingan antar focus pada
        # preview yang sama. Tampilkan juga label TAJAM/BURAM kasar.
        sharp = state.get("sharp", 0.0)
        sharp_txt = "sharp %.0f" % sharp
        if sharp >= 300:
            sharp_txt += " (TAJAM)"
            sharp_col = (0, 255, 0)
        elif sharp >= 100:
            sharp_txt += " (lumayan)"
            sharp_col = (0, 255, 255)
        else:
            sharp_txt += " (BURAM)"
            sharp_col = (0, 0, 255)
        cv2.putText(disp, sharp_txt, (w - 260, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, sharp_col, 2)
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
                    "SPACE=capture  A=autofocus  R=resolusi  C=CALIB  +/-=PWM  P=print  Q=keluar",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
        return disp

    def inside_calib_button(self, x, y):
        """True bila titik (x, y) di dalam tombol CALIB."""
        bx, by, bw, bh = self.calib_rect
        return bx <= x <= bx + bw and by <= y <= by + bh


# ---------------------------------------------------------------------------
# Popup setting tkinter (opsional; --no-tkinter untuk menonaktifkan)
# ---------------------------------------------------------------------------
class SettingsPopup:
    """Window setting tkinter terpisah (Toplevel) di samping preview OpenCV.

    Semua kontrol mengubah state dict yang SAMA dengan kontrol keyboard
    dan langsung berlaku (live apply). Slider kamera/Arduino di-debounce
    150 ms supaya tidak membanjiri kamera saat digeser. Keyboard dan
    popup disinkronkan dua arah: loop utama memanggil sync_from_state()
    HANYA bila state berubah (dirty flag), bukan setiap iterasi — update
    widget tkinter 30x per detik itu yang bikin lelet.

    Menutup popup (tombol X) = keluar dengan rapi, sama seperti Q.
    """

    def __init__(self, state, apply_camera, send_pwm, switch_resolution,
                 capture):
        """state: dict state main(). apply_camera/send_pwm: closure tanpa
        argumen. switch_resolution(tag): -> bool. capture(): -> bool."""
        self.state = state
        self._apply_camera = apply_camera
        self._send_pwm = send_pwm
        self._switch_resolution = switch_resolution
        self._capture = capture
        self.closed = False
        self._syncing = False
        self._apply_after_id = None
        self._pwm_after_id = None

        self.root = tk.Tk()
        self.root.withdraw()  # root disembunyikan; popup yang terlihat
        self.win = tk.Toplevel(self.root)
        self.win.title("Setting — Calib per-res")
        self.win.protocol("WM_DELETE_WINDOW", self._on_close)

        tags = [t for _w, _h, t in state["res_list"]]
        self.var_focus = tk.IntVar(value=int(state["focus"]))
        self.var_exposure = tk.IntVar(value=int(state["exposure"]))
        self.var_contrast = tk.IntVar(value=int(state["contrast"]))
        self.var_saturation = tk.IntVar(value=int(state["saturation"]))
        self.var_pwm = tk.IntVar(value=int(state["pwm"]))
        self.var_res = tk.StringVar(value=state["res_tag"])
        self.var_calib = tk.BooleanVar(value=bool(state["calib_on"]))
        self.scale_widgets = {}

        head = tk.Frame(self.win)
        head.pack(fill=tk.X, padx=10, pady=(10, 2))
        tk.Label(head, text="Setting — Calib per-res",
                 font=("TkDefaultFont", 11, "bold")).pack(side=tk.LEFT)
        tk.Label(head, text="(tutup window ini = keluar, seperti Q)").pack(
            side=tk.LEFT, padx=(8, 0))

        self._add_slider("Focus", self.var_focus, FOCUS_MIN, FOCUS_MAX,
                         self._on_cam_slider, "focus")
        self._add_slider("Exposure", self.var_exposure,
                         EXPOSURE_MIN, EXPOSURE_MAX,
                         self._on_cam_slider, "exposure")
        self._add_slider("Contrast", self.var_contrast,
                         CONTRAST_MIN, CONTRAST_MAX,
                         self._on_cam_slider, "contrast")
        self._add_slider("Saturation", self.var_saturation,
                         SATURATION_MIN, SATURATION_MAX,
                         self._on_cam_slider, "saturation")
        self._add_slider("PWM Arduino", self.var_pwm, PWM_MIN, PWM_MAX,
                         self._on_pwm_slider, "pwm")

        res_row = tk.Frame(self.win)
        res_row.pack(fill=tk.X, padx=10, pady=4)
        tk.Label(res_row, text="Resolusi:").pack(side=tk.LEFT)
        tk.OptionMenu(res_row, self.var_res, *tags,
                      command=self._on_res).pack(side=tk.LEFT, padx=(6, 0))

        calib_row = tk.Frame(self.win)
        calib_row.pack(fill=tk.X, padx=10, pady=4)
        tk.Checkbutton(calib_row,
                       text="Mode CALIB (ON = calib_<TAG>_NNN.png)",
                       variable=self.var_calib,
                       command=self._on_calib).pack(side=tk.LEFT)
        self.btn_capture = tk.Button(calib_row, text="Capture (Space)",
                                     command=self._on_capture)
        self.btn_capture.pack(side=tk.LEFT, padx=(12, 0))

        info = tk.Frame(self.win)
        info.pack(fill=tk.X, padx=10, pady=(4, 10))
        tk.Label(info, text="Output: %s" % state["output_dir"]).pack(
            anchor=tk.W)
        self.lbl_count = tk.Label(info, text="")
        self.lbl_count.pack(anchor=tk.W)
        self._refresh_count()

    def _add_slider(self, label, var, lo, hi, callback, key):
        """Satu baris slider horizontal. callback(key, value_str)."""
        frame = tk.Frame(self.win)
        frame.pack(fill=tk.X, padx=10, pady=2)
        tk.Label(frame, text=label, width=12, anchor=tk.W).pack(side=tk.LEFT)
        scale = tk.Scale(frame, variable=var, from_=lo, to=hi,
                         orient=tk.HORIZONTAL, length=260, showvalue=True,
                         command=lambda v, k=key: callback(k, v))
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.scale_widgets[key] = scale

    def _on_cam_slider(self, key, value):
        """Slider kamera digeser: update state, debounce apply ke kamera."""
        if self._syncing:
            return
        try:
            self.state[key] = int(float(value))
        except (TypeError, ValueError):
            return
        self._schedule("_apply_after_id", self._apply_camera_now)

    def _on_pwm_slider(self, key, value):
        """Slider PWM digeser: update state, debounce kirim ke Arduino."""
        if self._syncing:
            return
        try:
            self.state["pwm"] = int(float(value))
        except (TypeError, ValueError):
            return
        self._schedule("_pwm_after_id", self._send_pwm_now)

    def _schedule(self, attr, func):
        """Jadwalkan func 150 ms lagi; batalkan jadwal sebelumnya."""
        old = getattr(self, attr)
        if old is not None:
            try:
                self.root.after_cancel(old)
            except tk.TclError:
                pass
        try:
            setattr(self, attr, self.root.after(SLIDER_DEBOUNCE_MS, func))
        except tk.TclError:
            setattr(self, attr, None)

    def _apply_camera_now(self):
        self._apply_after_id = None
        if self.closed:
            return
        try:
            self._apply_camera()
        except Exception as exc:
            print("PERINGATAN: gagal apply setting kamera dari popup: %s"
                  % exc, flush=True)

    def _send_pwm_now(self):
        self._pwm_after_id = None
        if self.closed:
            return
        try:
            self._send_pwm()
        except Exception as exc:
            print("PERINGATAN: gagal kirim PWM dari popup: %s" % exc,
                  flush=True)

    def _on_res(self, tag):
        """Pilihan resolusi di popup diganti."""
        if self._syncing:
            return
        if tag == self.state["res_tag"]:
            return
        self._switch_resolution(tag)

    def _on_calib(self):
        """Toggle CALIB di popup."""
        if self._syncing:
            return
        self.state["calib_on"] = bool(self.var_calib.get())
        print("Mode CALIB: %s" % ("ON" if self.state["calib_on"] else "OFF"),
              flush=True)

    def _on_capture(self):
        """Tombol Capture di popup: pakai logika tangkap yang sama."""
        self._capture()

    def _on_close(self):
        """Tombol X popup: tandai tutup (loop utama keluar dengan rapi)."""
        self.closed = True
        try:
            self.win.destroy()
        except tk.TclError:
            pass

    def update(self):
        """Proses event tkinter sekali. Kembalikan False bila popup sudah
        ditutup / tidak bisa di-update lagi."""
        if self.closed:
            return False
        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.closed = True
            return False
        return True

    def sync_from_state(self):
        """Dorong nilai state (yang mungkin diubah keyboard) ke widget.
        Hanya set bila berbeda, supaya tidak mengganggu slider yang sedang
        digeser user."""
        if self.closed:
            return
        self._syncing = True
        try:
            pairs = ((self.var_focus, "focus"),
                     (self.var_exposure, "exposure"),
                     (self.var_contrast, "contrast"),
                     (self.var_saturation, "saturation"),
                     (self.var_pwm, "pwm"))
            for var, key in pairs:
                try:
                    if var.get() != int(self.state[key]):
                        var.set(int(self.state[key]))
                except tk.TclError:
                    self.closed = True
                    return
            if self.var_res.get() != self.state["res_tag"]:
                self.var_res.set(self.state["res_tag"])
            if self.var_calib.get() != bool(self.state["calib_on"]):
                self.var_calib.set(bool(self.state["calib_on"]))
            self._refresh_count()
        except tk.TclError:
            self.closed = True
        finally:
            self._syncing = False

    def _refresh_count(self):
        try:
            self.lbl_count.config(
                text="Foto ditangkap: %d (res ini: %d)"
                % (self.state["total"], self.state["per_res"]))
        except tk.TclError:
            self.closed = True

    def destroy(self):
        """Hancurkan window tkinter (tidak pernah melempar)."""
        for attr in ("_apply_after_id", "_pwm_after_id"):
            ident = getattr(self, attr, None)
            if ident is not None:
                try:
                    self.root.after_cancel(ident)
                except tk.TclError:
                    pass
                setattr(self, attr, None)
        try:
            self.root.destroy()
        except tk.TclError:
            pass
        self.closed = True


def _try_create_popup(state, apply_camera, send_pwm, switch_resolution,
                      capture):
    """Buat popup setting tkinter. Kembalikan SettingsPopup atau None bila
    tkinter tidak ada / window tidak bisa dibuka (lanjut tanpa popup,
    keyboard saja — tidak pernah crash karena popup)."""
    if not TK_AVAILABLE:
        print("PERINGATAN: tkinter tidak tersedia — jalan tanpa popup "
              "setting (keyboard saja).", flush=True)
        return None
    try:
        return SettingsPopup(state, apply_camera, send_pwm,
                             switch_resolution, capture)
    except Exception as exc:
        print("PERINGATAN: tidak bisa buka popup setting tkinter: %s — "
              "lanjut tanpa popup (keyboard saja)." % exc, flush=True)
        return None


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
               "  python calib_per_res.py --no-tkinter   (tanpa popup setting)\n"
               "\nPopup setting tkinter berisi slider Focus/Exposure/Contrast/\n"
               "Saturation/PWM, pilihan resolusi, toggle CALIB, tombol Capture.\n"
               "Menutup popup = keluar (seperti Q).\n"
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
    ap.add_argument("--preview-width", type=int, default=PREVIEW_WIDTH_DEFAULT,
                    help="lebar preview di layar (default 1280; kecilkan ke "
                         "960 atau 640 kalau masih lelet — preview hanya "
                         "untuk dilihat, bukan untuk diukur)")
    ap.add_argument("--no-tkinter", action="store_true",
                    help="jalan tanpa popup setting tkinter "
                         "(keyboard saja, seperti sebelumnya)")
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
    print("  preview width  : %d" % state["preview_width"], flush=True)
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
    if not 320 <= args.preview_width <= 3840:
        print("ERROR: --preview-width harus 320-3840, dapat %r"
              % args.preview_width, file=sys.stderr)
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
        "preview_width": int(args.preview_width),
        # dirty: True bila state diubah dari luar popup (keyboard/mouse),
        # supaya loop hanya memanggil popup.sync_from_state() kalau perlu.
        "dirty": False,
        "last_frame": None,  # frame terakhir (dipakai capture popup)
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

    # --- Helper yang dipakai tombol keyboard DAN popup tkinter ---
    def apply_camera_now():
        """Apply state focus/exposure/contrast/saturation ke kamera
        (dipakai slider popup)."""
        rb = apply_camera_settings(cam, state["focus"], state["exposure"],
                                   state["contrast"], state["saturation"])
        print("Kamera: focus=%s exp=%s contrast=%s sat=%s" % (
            rb["focus"], rb["exposure"], rb["contrast"],
            rb["saturation"]), flush=True)

    def switch_resolution_by_tag(tag):
        """Ganti resolusi ke tag (mis. '720'). Dipakai tombol R DAN
        OptionMenu popup. Kembalikan True bila berhasil."""
        target = None
        for i, (w, h, t) in enumerate(res_list):
            if t == tag:
                target = (i, w, h, t)
                break
        if target is None:
            print("PERINGATAN: resolusi tidak dikenal: %r" % tag, flush=True)
            return False
        new_idx, nw, nh, ntag = target
        if ntag == state["res_tag"]:
            return True
        prev_w, prev_h, prev_tag = (state["res_w"], state["res_h"],
                                    state["res_tag"])
        ok2, w2, h2 = set_camera_resolution(cam, nw, nh)
        if not ok2:
            print("PERINGATAN: kamera menolak resolusi %s (%dx%d), "
                  "aktual %dx%d — tetap di %s." % (
                      ntag, nw, nh, w2, h2, prev_tag), flush=True)
            set_camera_resolution(cam, prev_w, prev_h)
            apply_camera_settings(cam, state["focus"], state["exposure"],
                                  state["contrast"], state["saturation"])
            return False
        state["res_idx"] = new_idx
        state["res_w"], state["res_h"], state["res_tag"] = nw, nh, ntag
        state["per_res"] = 0
        state["dirty"] = True  # popup perlu sync (res + hitungan berubah)
        apply_camera_settings(cam, state["focus"], state["exposure"],
                              state["contrast"], state["saturation"])
        print("Resolusi -> %s (%dx%d)" % (ntag, nw, nh), flush=True)
        return True

    def capture_now():
        """Tangkap satu foto (dipakai tombol Space DAN tombol popup).
        Kembalikan True bila tersimpan."""
        prefix = "calib" if state["calib_on"] else "shot"
        try:
            ok_f, fresh = cam.read()
            shot = (fresh if (ok_f and fresh is not None)
                    else state.get("last_frame"))
            if shot is None:
                print("GAGAL capture: tidak ada frame.", flush=True)
                return False
            path, _n = capture_filename(output_dir, prefix,
                                        state["res_tag"])
            if cv2.imwrite(path, shot):
                state["total"] += 1
                state["per_res"] += 1
                state["dirty"] = True  # popup perlu sync (hitungan berubah)
                print("Tersimpan: %s (%dx%d, %s)" % (
                    path, shot.shape[1], shot.shape[0], prefix), flush=True)
                return True
            print("GAGAL simpan: %s" % path, flush=True)
            return False
        except Exception as exc:
            print("GAGAL capture: %s" % exc, flush=True)
            return False

    def autofocus():
        """Cari focus paling tajam, 3 level (50 -> 10 -> 2), lalu set focus.

        Dipakai saat kalibrasi: kertas catur harus difoto pada focus
        paling tajam supaya sudut terdeteksi presisi dan mm/px akurat.
        Level 1 kasar focus 0..1000 langkah 50, level 2 +-50 langkah 10,
        level 3 +-10 langkah 2 di sekitar yang terbaik. Setiap langkah:
        set focus, baca frame, hitung sharpness pada ukuran preview
        (perbandingan relatif, yang dicari nilainya TERTINGGI).
        Kembalikan (focus, sharp) terbaik. Lama total ~10 detik.

        Kenapa bukan binary search murni (ternary search): sharpness vs
        focus itu unimodal tapi ber-noise, dan ternary search bisa salah
        buang sepertiga interval karena satu perbandingan yang kena noise
        lalu kehilangan puncak selamanya (simulasi: puncak di focus 0
        ketemu 780, puncak 1000 ketemu 339). Sweep linear 3 level lebih
        robust karena sampling semua titik dan tidak pernah membuang
        daerah. Supaya tetap cepat walau 3 level, tiap langkah sweep
        pakai settle cepat (0,15 detik + buang 2 frame, bukan 0,3 detik
        + 5 frame); focus akhir tetap di-set dengan settle normal.
        """
        print("Autofocus (50 -> 10 -> 2): cari focus paling tajam ...",
              flush=True)
        pw = state["preview_width"]
        cache = {}
        n_eval = [0]

        def sharp_at_fast(focus):
            if focus in cache:
                return cache[focus]
            n_eval[0] += 1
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
            scale = min(1.0, pw / float(fw))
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
                print("  focus %4d -> sharp %.0f" % (f, s), flush=True)
                if s > best_s:
                    best_f, best_s = f, s
                f += step
            return best_f, best_s

        best_f, best_s = sweep(FOCUS_MIN, FOCUS_MAX, 50)
        if best_f is None:
            print("Autofocus GAGAL: tidak ada frame.", flush=True)
            return None, None
        lo = max(FOCUS_MIN, best_f - 50)
        hi = min(FOCUS_MAX, best_f + 50)
        best_f, best_s = sweep(lo, hi, 10)
        lo = max(FOCUS_MIN, best_f - 10)
        hi = min(FOCUS_MAX, best_f + 10)
        best_f, best_s = sweep(lo, hi, 2)
        state["focus"] = int(best_f)
        state["dirty"] = True  # popup perlu sync (slider focus)
        apply_camera_now()
        print("Autofocus SELESAI: focus=%d sharp=%.0f (%d titik diuji)"
              % (best_f, best_s, n_eval[0]), flush=True)
        return best_f, best_s

    # --- Jendela preview + tombol CALIB ---
    window = ("Calib per-res — SPACE=capture, A=autofocus, R=resolusi, "
              "C=CALIB, Q=keluar")
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    overlay = Overlay()

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and overlay.inside_calib_button(x, y):
            state["calib_on"] = not state["calib_on"]
            state["dirty"] = True  # popup perlu sync (toggle CALIB)
            print("Mode CALIB: %s" % ("ON" if state["calib_on"] else "OFF"),
                  flush=True)

    cv2.setMouseCallback(window, on_mouse)

    # --- Popup setting tkinter (opsional; tutup popup = keluar rapi) ---
    popup = None
    if not args.no_tkinter:
        popup = _try_create_popup(
            state, apply_camera_now,
            lambda: _send_pwm(lamp, state),
            switch_resolution_by_tag, capture_now)
        if popup is not None:
            print("Popup setting tkinter terbuka "
                  "(tutup window itu = keluar).", flush=True)
    else:
        print("Tanpa popup setting (--no-tkinter).", flush=True)

    print()
    print("Preview jalan. SPACE=capture, A=autofocus (cari focus paling "
          "tajam), R=ganti resolusi, C/klik=CALIB, +/-=PWM, P=print, "
          "Q=keluar.", flush=True)
    print("CATATAN KALIBRASI: taruh kertas catur DI ATAS plat (bidang sama "
          "dengan permukaan plat), bukan di meja. Lalu tekan A untuk "
          "autofocus sebelum capture.", flush=True)

    try:
        while True:
            try:
                ok, frame = cam.read()
            except Exception as exc:
                print("PERINGATAN: cam.read() gagal: %s" % exc, flush=True)
                ok, frame = False, None
            if not ok or frame is None:
                # Jangan crash karena satu frame gagal; coba lagi.
                # Popup tetap diproses supaya bisa ditutup untuk keluar.
                time.sleep(0.05)
                if popup is not None and not popup.update():
                    print("Popup setting ditutup — keluar.", flush=True)
                    break
                continue
            state["last_frame"] = frame
            # Perkecil untuk layar (frame asli tetap dipakai saat capture).
            # INTER_LINEAR, bukan INTER_AREA: preview hanya untuk dilihat,
            # kualitas interpolasi tidak penting, dan INTER_AREA di 4K
            # tiap frame adalah bottleneck terbesar. Cek frame hitam
            # dilakukan pada frame preview yang SUDAH diperkecil (bukan
            # cvtColor full 4K): mean BGR cukup untuk ambang < 10.
            fh, fw = frame.shape[:2]
            scale = min(1.0, state["preview_width"] / float(fw))
            if scale < 1.0:
                disp = cv2.resize(frame, (int(fw * scale), int(fh * scale)),
                                  interpolation=cv2.INTER_LINEAR)
            else:
                disp = frame.copy()
            try:
                state["black_frame"] = float(disp.mean()) < BLACK_GRAY_MEAN
            except Exception:
                state["black_frame"] = False
            # Ketajaman live pada frame preview (murah: Laplacian pada
            # preview yang sudah diperkecil). Dipakai overlay + autofocus.
            try:
                state["sharp"] = sharpness(disp)
            except Exception:
                state["sharp"] = 0.0
            disp = overlay.draw(disp, state)
            cv2.imshow(window, disp)
            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # Q / Esc
                print("Keluar.", flush=True)
                break
            if key in (ord("c"), ord("C")):  # toggle CALIB
                state["calib_on"] = not state["calib_on"]
                state["dirty"] = True  # popup perlu sync
                print("Mode CALIB: %s" % ("ON" if state["calib_on"] else "OFF"),
                      flush=True)
            elif key in (ord("r"), ord("R")):  # ganti resolusi
                next_tag = res_list[(state["res_idx"] + 1)
                                    % len(res_list)][2]
                switch_resolution_by_tag(next_tag)
            elif key == 32:  # SPACE = capture (sama dengan tombol popup)
                capture_now()
            elif key in (ord("a"), ord("A")):  # autofocus
                autofocus()
            elif key in (82, ord("+"), ord("=")):  # Up / +
                state["pwm"] = min(255, state["pwm"] + PWM_STEP)
                state["dirty"] = True  # popup perlu sync (slider PWM)
                _send_pwm(lamp, state)
            elif key in (84, ord("-"), ord("_")):  # Down / -
                state["pwm"] = max(0, state["pwm"] - PWM_STEP)
                state["dirty"] = True  # popup perlu sync (slider PWM)
                _send_pwm(lamp, state)
            elif key in (ord("p"), ord("P")):  # print setting
                print_settings(state)
            # Popup tkinter: proses event setiap iterasi (murah bila idle),
            # tapi sinkronkan widget HANYA bila state berubah (dirty flag).
            # Dulu sync_from_state() dipanggil tiap iterasi — update widget
            # tkinter 30x/detik itu yang bikin lelet.
            if popup is not None:
                if state.get("dirty"):
                    popup.sync_from_state()
                    state["dirty"] = False
                if not popup.update():
                    print("Popup setting ditutup — keluar.", flush=True)
                    break
    finally:
        if popup is not None:
            popup.destroy()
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
