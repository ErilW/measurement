"""Tahap 2 - Pengukuran, 5 subtahap:

    S1 Akuisisi        : ambil frame kamera atau muat citra dari file.
                         Bila profil aktif berdomain "undistorted" dan
                         K/D tersedia, citra di-undistort dulu (sama
                         seperti halaman live lama). Tombol Zoom 1
                         (Center): zoom 1.0 + pan 0, citra pas di
                         tengah, capture gampang.
    S2 Deteksi + ID    : deteksi plat + lubang. Bila registrasi yang
                         dipilih bersifat kanonik, citra live di-warp
                         (rectified) ke frame register HANYA sebagai
                         tahap pendukung: orientasi plat ditentukan dan
                         ID diputuskan di frame kotak itu, lalu ID
                         dipindahkan kembali ke blob pada citra asli.
                         Pengukuran TIDAK memakai hasil warp/crop
                         kotak; ratio citra deteksi asli tidak diubah.
                         Registrasi lama (polygon / tanpa polygon)
                         tetap didukung lewat assign_registered_ids.
                         Tanpa registrasi, ID = urutan baca + peringatan
                         tidak aman orientasi. Tombol Registrasi Plat
                         dari Citra Ini membuat registrasi kanonik: plat
                         di-rectified, gambar rectified disimpan, semua
                         lubang didaftarkan di koordinat kanonik dengan
                         nominal yang diset saat itu juga.
    S3 Kondisi Citra   : RAW / Bicubic / model SR (core.sr_inference),
                         diterapkan pada citra kerja asli.
    S4 Pengukuran      : MIC (ukuran fungsional, core.mic) atau fit
                         lingkaran LS subpiksel (object_measurement),
                         pada citra asli (bukan hasil rectified).
                         Keduanya selalu dihitung; yang dipilih yang
                         disimpan.
    S5 Hasil & Simpan  : susun MeasurementRun, simpan via core.storage.
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.mic import measure_hole_mic
from core.plate_detection import (
    assign_ids_canonical,
    assign_registered_ids,
    canonical_pattern_check,
    canonical_size_for_quad,
    detect_holes_rectified,
    detect_plate_and_holes,
    rectify_plate,
    transfer_ids_to_live,
)
from core.storage import HoleMeasurement, MeasurementRun
from object_measurement import ObjectMeasurement
from ui.widgets.camera_view import CameraView


class Tahap2Pengukuran(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.ctx = ctx

        self.image = None        # citra asli (native), BGR
        self.work = None         # citra kerja (sesudah undistort bila perlu)
        self.image_source = ""
        self.holes = []          # blob pada citra basis (kanonik bila mode kanonik)
        self.plate_contour = None
        self.aligned = None      # citra live sesudah rectified ke frame register
        self.warp_M = None       # matriks live px -> kanonik px
        self.assignments = None  # hasil assign ID, atau None
        self.registration = None
        self.processed = None    # citra sesudah S3
        self.scale = 1.0
        self.model_name = "RAW"
        self.method = "MIC"
        self.results = []

        root = QVBoxLayout(self)
        root.addWidget(QLabel("<b>Tahap 2 - Pengukuran</b>"))

        self.view = CameraView("PRATINJAU")
        root.addWidget(self.view, 1)

        # ── S1 Akuisisi ──────────────────────────────────────────────
        g1 = QGroupBox("S1 - Akuisisi")
        l1 = QHBoxLayout(g1)
        self.btn_grab = QPushButton("Ambil Frame Kamera")
        self.btn_grab.clicked.connect(self._grab_frame)
        self.btn_load = QPushButton("Muat Citra dari File...")
        self.btn_load.clicked.connect(self._load_file)
        self.btn_zoom1 = QPushButton("Zoom 1 (Center)")
        self.btn_zoom1.setToolTip(
            "Zoom 1 = citra pas di tengah pratinjau, biar capture gampang"
        )
        self.btn_zoom1.clicked.connect(lambda: self.view.reset_zoom())
        self.chk_live = QCheckBox("Preview live")
        self.chk_live.toggled.connect(self._toggle_live)
        self.lbl_s1 = QLabel("belum ada citra")
        l1.addWidget(self.btn_grab)
        l1.addWidget(self.btn_load)
        l1.addWidget(self.btn_zoom1)
        l1.addWidget(self.chk_live)
        l1.addWidget(self.lbl_s1, 1)
        root.addWidget(g1)

        # ── S2 Deteksi + ID + Registrasi ─────────────────────────────
        g2 = QGroupBox("S2 - Deteksi Plat + Lubang + Pasang ID")
        l2 = QHBoxLayout(g2)
        l2.addWidget(QLabel("Registrasi:"))
        self.cmb_reg = QComboBox()
        self.cmb_reg.addItem("Tanpa registrasi (urutan baca)", None)
        reg_dir = self.ctx.data_dir / "registrations"
        if reg_dir.exists():
            for sub in sorted(reg_dir.iterdir()):
                reg_json = sub / "registration.json"
                if reg_json.exists():
                    self.cmb_reg.addItem(sub.name, str(reg_json))
        self.btn_detect = QPushButton("Deteksi + Pasang ID")
        self.btn_detect.clicked.connect(self._detect)
        self.btn_register = QPushButton("Registrasi Plat dari Citra Ini")
        self.btn_register.setToolTip(
            "Buat registrasi kanonik: plat di-rectified jadi kotak lurus, "
            "gambar rectified disimpan, semua lubang didaftarkan dengan "
            "nominal yang diset sekarang."
        )
        self.btn_register.clicked.connect(self._register_clicked)
        self.lbl_s2 = QLabel("-")
        l2.addWidget(self.cmb_reg)
        l2.addWidget(self.btn_detect)
        l2.addWidget(self.btn_register)
        l2.addWidget(self.lbl_s2, 1)
        root.addWidget(g2)

        # ── S3 Kondisi Citra ─────────────────────────────────────────
        g3 = QGroupBox("S3 - Kondisi Citra (SR)")
        l3 = QHBoxLayout(g3)
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(self.ctx.sr.get_all_model_names())
        self.btn_sr = QPushButton("Terapkan")
        self.btn_sr.clicked.connect(self._apply_condition)
        self.lbl_s3 = QLabel("-")
        l3.addWidget(QLabel("Model:"))
        l3.addWidget(self.cmb_model)
        l3.addWidget(self.btn_sr)
        l3.addWidget(self.lbl_s3, 1)
        root.addWidget(g3)

        # ── S4 Pengukuran ────────────────────────────────────────────
        g4 = QGroupBox("S4 - Pengukuran Lubang")
        l4 = QVBoxLayout(g4)
        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Metode:"))
        self.cmb_method = QComboBox()
        self.cmb_method.addItems(
            ["MIC (ukuran fungsional)", "Fit LS Subpiksel"]
        )
        self.cmb_method.currentIndexChanged.connect(
            lambda i: setattr(self, "method", "MIC" if i == 0 else "FIT")
        )
        row4.addWidget(self.cmb_method)
        self.btn_measure = QPushButton("Ukur Semua Lubang")
        self.btn_measure.clicked.connect(self._measure)
        self.lbl_s4 = QLabel("butuh profil kalibrasi aktif berisi H")
        row4.addWidget(self.btn_measure)
        row4.addWidget(self.lbl_s4, 1)
        l4.addLayout(row4)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ID", "Pusat px", "D terpilih (mm)", "D metode lain (mm)",
             "Nominal (mm)", "Status"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        l4.addWidget(self.table)
        root.addWidget(g4, 1)

        # ── S5 Hasil & Simpan ────────────────────────────────────────
        g5 = QGroupBox("S5 - Hasil & Simpan")
        l5 = QHBoxLayout(g5)
        l5.addWidget(QLabel("Nama plat:"))
        self.edt_plate = QLineEdit("Plat UI")
        l5.addWidget(self.edt_plate)
        l5.addWidget(QLabel("Toleransi (mm):"))
        self.spn_tol = QDoubleSpinBox()
        self.spn_tol.setRange(0.01, 5.0)
        self.spn_tol.setSingleStep(0.05)
        self.spn_tol.setValue(0.20)
        l5.addWidget(self.spn_tol)
        self.btn_save = QPushButton("Simpan Run")
        self.btn_save.clicked.connect(self._save_run)
        l5.addWidget(self.btn_save)
        self.lbl_s5 = QLabel("-")
        l5.addWidget(self.lbl_s5, 1)
        root.addWidget(g5)

    # ── K/D helpers ──────────────────────────────────────────────────
    def _resolve_KD(self, profile):
        """K, D dari profil aktif; fallback file intrinsik di root."""
        if profile is not None and profile.camera_matrix is not None \
                and profile.dist_coeffs is not None:
            return (
                np.array(profile.camera_matrix, dtype=np.float64).reshape(3, 3),
                np.array(profile.dist_coeffs, dtype=np.float64).ravel(),
            )
        path = Path(self.ctx.root_dir) / "camera_intrinsic_calibration.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return (
                    np.array(data["camera_matrix"], dtype=np.float64),
                    np.array(data["dist_coeffs"], dtype=np.float64),
                )
            except (ValueError, KeyError):
                pass
        return None, None

    def _base_image(self):
        """Citra basis S3/S4: selalu citra kerja asli.

        Hasil rectified kanonik hanya tahap pendukung orientasi/ID di
        S2; tidak pernah jadi basis pengukuran, agar ratio citra
        deteksi asli tidak rusak oleh warp/crop kotak.
        """
        return self.work

    # ── S1 ───────────────────────────────────────────────────────────
    def _toggle_live(self, on: bool) -> None:
        if on:
            self.ctx.controller.frame_ready.connect(self._on_live_frame)
        else:
            try:
                self.ctx.controller.frame_ready.disconnect(self._on_live_frame)
            except RuntimeError:
                pass

    def _on_live_frame(self, frame, _ts) -> None:
        self.view.set_frame(frame)

    def _set_image(self, image, source: str) -> None:
        self.image = image
        self.image_source = source
        profile = self.ctx.controller.get_active_profile()
        note = ""
        self.work = image
        if profile is not None and profile.coordinate_domain == "undistorted":
            K, D = self._resolve_KD(profile)
            if K is not None:
                self.work = cv2.undistort(image, K, D)
                note = " | di-undistort (domain profil: undistorted)"
            else:
                note = " | PERINGATAN: profil undistorted tapi K/D tidak ada"
        self.holes = []
        self.plate_contour = None
        self.aligned = None
        self.warp_M = None
        self.assignments = None
        self.registration = None
        self.processed = None
        self.results = []
        self.table.setRowCount(0)
        h, w = image.shape[:2]
        self.lbl_s1.setText(f"{source}: {w}x{h}{note}")
        self.lbl_s2.setText("-")
        self.lbl_s3.setText("-")
        self.lbl_s4.setText("-")
        self.lbl_s5.setText("-")
        self.view.set_frame(self.work)

    def _grab_frame(self) -> None:
        frame = self.ctx.controller.latest_frame
        if frame is None:
            QMessageBox.information(
                self, "Akuisisi",
                "Belum ada frame. Jalankan kamera dulu dari sidebar.",
            )
            return
        self._set_image(frame.copy(), "kamera")

    def _load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih citra plat", "", "Citra (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Akuisisi", "Citra tidak bisa dibaca.")
            return
        self._set_image(image, path)

    # ── S2 ───────────────────────────────────────────────────────────
    def _load_selected_registration(self):
        reg_path = self.cmb_reg.currentData()
        self.registration = None
        if reg_path:
            try:
                self.registration = json.loads(
                    Path(reg_path).read_text(encoding="utf-8")
                )
            except ValueError:
                self.registration = None
        return self.registration

    def _detect(self) -> None:
        if self.work is None:
            QMessageBox.information(self, "Deteksi", "Lakukan S1 dulu.")
            return
        detection = detect_plate_and_holes(self.work)
        if detection.get("error"):
            self.lbl_s2.setText(f"gagal: {detection['error']}")
            return
        self.plate_contour = detection.get("plate_contour")
        registration = self._load_selected_registration()
        self.aligned = None
        self.warp_M = None
        self.assignments = None
        overlay_base = self.work
        labels = {}
        status = ""

        canonical_done = False
        if registration is not None and registration.get("canonical_size"):
            # Mode kanonik (TAHAP PENDUKUNG): warp live ke frame
            # register untuk memutuskan orientasi + ID, lalu ID
            # dipindahkan ke blob citra asli. Pengukuran tetap pada
            # citra asli, bukan hasil warp kotak ini.
            W, H = (int(v) for v in registration["canonical_size"])
            rectified, M, _size = rectify_plate(
                self.work, self.plate_contour, out_size=(W, H)
            )
            holes_c = (
                detect_holes_rectified(rectified)
                if rectified is not None else []
            )
            transferred = None
            if rectified is not None and holes_c:
                res_c = assign_ids_canonical(registration, holes_c, W, H)
                transferred = transfer_ids_to_live(
                    registration, res_c, M, detection["holes"]
                )
            if transferred is not None:
                canonical_done = True
                self.holes = detection["holes"]
                self.assignments = transferred["assignments"]
                labels = {
                    e["live_index"]: e["hole_id"]
                    for e in self.assignments if e["live_index"] is not None
                }
                status = transferred["message"]
                if transferred["ambiguous"]:
                    status += " | AMBIGU: rotasi tidak unik, periksa manual!"
                self.edt_plate.setText(
                    registration.get("plate_name", self.edt_plate.text())
                )
            else:
                status = "Rectified pendukung gagal, jatuh ke mode lama. "
        if not canonical_done and registration is not None:
            # Mode lama: polygon 4-rotasi / pola titik pada citra kerja.
            self.holes = detection["holes"]
            res = assign_registered_ids(registration, detection)
            self.assignments = res["assignments"]
            labels = {
                e["live_index"]: e["hole_id"]
                for e in self.assignments if e["live_index"] is not None
            }
            status += res["message"]
            if res["ambiguous"]:
                status += " | AMBIGU: orientasi/ID tidak unik, periksa manual!"
            self.edt_plate.setText(
                registration.get("plate_name", self.edt_plate.text())
            )
        if self.assignments is None:
            self.holes = detection["holes"]
            status = (
                f"{len(self.holes)} lubang, ID urutan baca "
                "(TIDAK aman orientasi: putar plat = ID ikut berputar)"
            )

        overlay = overlay_base.copy()
        for i, hole in enumerate(self.holes):
            cx, cy = int(hole["center"][0]), int(hole["center"][1])
            r = int(hole["radius"])
            label = labels.get(
                i, f"L{i + 1}" if self.assignments is None else "?"
            )
            cv2.circle(overlay, (cx, cy), r, (0, 255, 0), 3)
            cv2.putText(
                overlay, label, (cx + r + 4, cy),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3,
            )
        self.view.set_frame(overlay)
        self.lbl_s2.setText(status)

    # ── S2b Registrasi kanonik baru ──────────────────────────────────
    def _prepare_canonical(self):
        """Deteksi plat pada citra kerja lalu rectified. None bila gagal.

        Ukuran frame kanonik dihitung dari H profil aktif lewat
        canonical_size_for_quad (ukuran fisik plat dalam mm), BUKAN
        dari panjang tepi foto: tepi jauh lebih pendek di foto karena
        perspektif, dan ukuran dari tepi foto membuat lingkaran jadi
        elips ~10% di frame kanonik.
        """
        detection = detect_plate_and_holes(self.work)
        if detection.get("error") or detection.get("plate_contour") is None:
            return None
        profile = self.ctx.controller.get_active_profile()
        manager = self.ctx.calibration_manager
        if profile is None or manager.get_H(profile) is None:
            return None
        size = canonical_size_for_quad(
            detection["plate_contour"], manager.get_H(profile)
        )
        if size is None:
            return None
        rectified, _M, size = rectify_plate(
            self.work, detection["plate_contour"], out_size=size
        )
        if rectified is None:
            return None
        holes_c = detect_holes_rectified(rectified)
        if not holes_c:
            return None
        return {"rectified": rectified, "holes": holes_c, "size": size}

    def _register_clicked(self) -> None:
        if self.work is None:
            QMessageBox.information(
                self, "Registrasi", "Lakukan S1 dulu (ambil/muat citra plat)."
            )
            return
        pending = self._prepare_canonical()
        if pending is None:
            QMessageBox.warning(
                self, "Registrasi",
                "Registrasi kanonik butuh: plat terdeteksi di citra ini "
                "DAN profil kalibrasi aktif berisi H (ukuran frame "
                "kanonik dihitung dari H agar lingkaran tidak jadi "
                "elips). Aktifkan profil di Tahap 1 dulu.",
            )
            return
        holes_c = pending["holes"]
        dlg = QDialog(self)
        dlg.setWindowTitle("Registrasi Plat Baru (Kanonik)")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            "Plat sudah di-rectified jadi kotak lurus. Isi nama plat dan "
            "nominal tiap lubang (kosongkan bila belum tahu)."
        ))
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Nama plat:"))
        edt_name = QLineEdit("Plat Baru")
        name_row.addWidget(edt_name, 1)
        lay.addLayout(name_row)
        table = QTableWidget(len(holes_c), 3)
        table.setHorizontalHeaderLabels(
            ["ID", "Radius (px kanonik)", "Nominal (mm)"]
        )
        for i, hole in enumerate(holes_c):
            id_item = QTableWidgetItem(f"H{i + 1:02d}")
            id_item.setFlags(id_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(i, 0, id_item)
            r_item = QTableWidgetItem(f"{hole['radius']:.1f}")
            r_item.setFlags(r_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(i, 1, r_item)
            table.setItem(i, 2, QTableWidgetItem(""))
        lay.addWidget(table)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        nominals = []
        for i in range(len(holes_c)):
            item = table.item(i, 2)
            try:
                value = float(item.text()) if item and item.text().strip() else None
            except ValueError:
                value = None
            nominals.append(value if value and value > 0 else None)
        name = edt_name.text().strip() or "Plat Baru"
        self._save_registration(name, nominals, pending)

    def _save_registration(self, plate_name: str, nominals=None, pending=None):
        if pending is None:
            pending = self._prepare_canonical()
            if pending is None:
                return None
        rectified = pending["rectified"]
        holes_c = pending["holes"]
        W, H = pending["size"]
        plate_id = "PLATE_" + uuid.uuid4().hex[:8].upper()

        holes_payload = []
        for i, hole in enumerate(holes_c):
            contour_pts = []
            if hole.get("contour") is not None:
                pts = np.asarray(hole["contour"]).reshape(-1, 2)
                step = max(1, len(pts) // 150)
                contour_pts = pts[::step].tolist()
            entry = {
                "hole_id": f"H{i + 1:02d}",
                "name": f"H{i + 1:02d}",
                "center": [float(hole["center"][0]), float(hole["center"][1])],
                "size": float(hole.get("size") or 2.0 * hole["radius"]),
                "radius": float(hole["radius"]),
                "area": float(hole.get("area", 0.0)),
                "contour_polygon": contour_pts,
            }
            if nominals is not None and i < len(nominals) \
                    and nominals[i] is not None:
                entry["nominal_mm"] = float(nominals[i])
            holes_payload.append(entry)

        centers = [tuple(h["center"]) for h in holes_payload]
        sizes = [h["size"] for h in holes_payload]
        ambiguous_rots = canonical_pattern_check(centers, sizes, W, H)
        registration = {
            "schema_version": 4,
            "registration_id": plate_id,
            "plate_name": plate_name,
            "reference_image": "reference.png",
            "reference_resolution": [W, H],
            "coordinate_system": "canonical_rectified",
            "canonical": True,
            "canonical_size": [W, H],
            "plate_boundary_polygon": [
                [0.0, 0.0], [float(W), 0.0],
                [float(W), float(H)], [0.0, float(H)],
            ],
            "detection_parameters": {
                "restrict_to_plate": True,
                "min_area": 30.0,
                "max_area": 2000000.0,
                "plate_threshold": 90,
                "hole_thresholds": [90, 128, 150],
                "deduplication_distance_px": 8.0,
            },
            "holes": holes_payload,
            "orientation": {
                "method": "canonical_rectified",
                "canonical_size": [W, H],
                "ambiguous_rotations_deg": ambiguous_rots,
                "orientation_known": not ambiguous_rots,
                "note": (
                    "Orientasi plat = frame kanonik rectified ini. Saat "
                    "pengukuran, citra live di-warp ke frame yang sama "
                    "lalu rotasi fisik plat dipulihkan dari pola pusat "
                    "lubang. orientation_known=false berarti pola lubang "
                    "simetris pada rotasi " + str(ambiguous_rots) +
                    " sehingga rotasi itu tidak bisa dibedakan dari pola."
                ),
            },
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        folder = self.ctx.data_dir / "registrations" / plate_id
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "reference.png"), rectified)
        (folder / "registration.json").write_text(
            json.dumps(registration, indent=2), encoding="utf-8"
        )
        self.cmb_reg.addItem(plate_name, str(folder / "registration.json"))
        self.cmb_reg.setCurrentIndex(self.cmb_reg.count() - 1)
        self._detect()
        verdict = (
            "orientasi unik, ketahuan dari pola"
            if not ambiguous_rots else
            f"PERINGATAN: pola simetris pada rotasi {ambiguous_rots}, "
            "orientasi tidak bisa dibedakan dari pola saja"
        )
        self.lbl_s2.setText(
            f"Registrasi kanonik tersimpan: {plate_id} ({plate_name}), "
            f"{len(holes_payload)} lubang, frame {W}x{H}, {verdict}."
        )
        return registration

    # ── S3 ───────────────────────────────────────────────────────────
    def _apply_condition(self) -> None:
        base = self._base_image()
        if base is None:
            QMessageBox.information(self, "Kondisi Citra", "Lakukan S1 dulu.")
            return
        self.model_name = self.cmb_model.currentText()
        self.lbl_s3.setText(
            f"Memproses {self.model_name} (engine resmi, unduh bobot "
            "bila pertama kali; bisa beberapa menit)..."
        )
        QApplication.processEvents()
        try:
            self.processed = self.ctx.sr.apply_sr(base, self.model_name)
        except Exception as exc:
            self.processed = None
            self.lbl_s3.setText(f"{self.model_name} GAGAL: {exc}")
            QMessageBox.critical(
                self, "Kondisi Citra Gagal",
                f"Model {self.model_name} gagal dijalankan.\n\n{exc}",
            )
            return
        self.scale = self.processed.shape[1] / base.shape[1]
        h, w = self.processed.shape[:2]
        self.lbl_s3.setText(
            f"{self.model_name} pada citra kerja asli: keluaran {w}x{h} "
            f"(skala x{self.scale:.0f})"
        )
        self.view.set_frame(self.processed)

    # ── S4 ───────────────────────────────────────────────────────────
    def _targets(self):
        """Daftar (hole_id, blob, nominal_preset) yang akan diukur."""
        out = []
        if self.assignments is not None:
            for entry in self.assignments:
                if entry["live_index"] is not None:
                    out.append((
                        entry["hole_id"],
                        self.holes[entry["live_index"]],
                        entry["nominal_mm"],
                    ))
        else:
            for i, blob in enumerate(self.holes):
                out.append((f"L{i + 1}", blob, None))
        return out

    def _measure(self) -> None:
        if self.work is None or not self.holes:
            QMessageBox.information(self, "Pengukuran", "Lakukan S1 dan S2 dulu.")
            return
        if self.processed is None:
            self.processed = self._base_image()
            self.scale = 1.0
            self.model_name = "RAW"
        profile = self.ctx.controller.get_active_profile()
        manager = self.ctx.calibration_manager
        if profile is None or manager.get_H(profile) is None:
            QMessageBox.warning(
                self, "Pengukuran",
                "Tidak ada profil kalibrasi aktif berisi H. "
                "Aktifkan profil di Tahap 1.",
            )
            return
        H = manager.get_H(profile)
        H_inv = np.linalg.inv(H)  # hitung dari H, jangan percaya H_inv tersimpan
        s = self.scale
        # Pengukuran pada citra asli: processed px -> live px -> mm.
        H_total = H @ np.diag([1.0 / s, 1.0 / s, 1.0])
        H_total_inv = np.diag([s, s, 1.0]) @ H_inv
        measurer = ObjectMeasurement(H_total, H_total_inv)

        def to_mm(center_proc, radius_proc):
            c = np.array([center_proc[0], center_proc[1], 1.0])
            px = np.array([center_proc[0] + radius_proc, center_proc[1], 1.0])
            py = np.array([center_proc[0], center_proc[1] + radius_proc, 1.0])
            mc = H_total @ c
            mx = H_total @ px
            my = H_total @ py
            mc = mc / mc[2]
            mx = mx / mx[2]
            my = my / my[2]
            return float(np.hypot(*(mx[:2] - mc[:2])) + np.hypot(*(my[:2] - mc[:2])))

        targets = self._targets()
        self.results = []
        self.table.setRowCount(len(targets))
        ok = 0
        for row, (hole_id, blob, nominal_preset) in enumerate(targets):
            cx, cy = blob["center"]            # koordinat citra asli
            cr = blob["radius"]
            cxp, cyp, rp = cx * s, cy * s, cr * s

            # MIC pada citra terproses
            half = 2.2 * rp
            x0 = max(0, int(cxp - half))
            y0 = max(0, int(cyp - half))
            x1 = min(self.processed.shape[1], int(cxp + half))
            y1 = min(self.processed.shape[0], int(cyp + half))
            mic = measure_hole_mic(
                self.processed, roi=(x0, y0, x1 - x0, y1 - y0)
            )
            mic_mm = mic_px_native = None
            if not mic.get("error"):
                mic_mm = to_mm(
                    (mic["center_x"], mic["center_y"]), mic["radius_px"]
                )
                mic_px_native = mic["diameter_px"] / s

            # Fit LS subpiksel pada citra terproses
            fx0 = max(0, int(cxp - 1.6 * rp))
            fy0 = max(0, int(cyp - 1.6 * rp))
            fx1 = min(self.processed.shape[1], int(cxp + 1.6 * rp))
            fy1 = min(self.processed.shape[0], int(cyp + 1.6 * rp))
            fit = measurer.measure_hole(
                self.processed, roi=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                method="subpixel",
            )
            fit_mm = None
            if fit and not fit.get("error"):
                fit_mm = float(fit["diameter_mm"])

            if self.method == "MIC":
                chosen_mm, chosen_px, other_mm = mic_mm, mic_px_native, fit_mm
            else:
                chosen_mm, other_mm = fit_mm, mic_mm
                chosen_px = None
                if fit_mm is not None:
                    # diameter px basis dari skala lokal H_total di pusat
                    pa = H_total @ np.array([cxp, cyp, 1.0])
                    pb = H_total @ np.array([cxp + 10.0, cyp, 1.0])
                    pa = pa / pa[2]
                    pb = pb / pb[2]
                    local = float(np.hypot(*(pb[:2] - pa[:2])) / 10.0)
                    chosen_px = fit_mm / local if local > 0 else 0.0

            if chosen_mm is None:
                self._set_row(
                    row, hole_id, cx, cy, None, other_mm, nominal_preset,
                    "GAGAL ukur",
                )
                self.results.append({"hole_id": hole_id, "error": "ukur gagal"})
                continue
            self._set_row(
                row, hole_id, cx, cy, chosen_mm, other_mm, nominal_preset,
                "TERUKUR",
            )
            self.results.append({
                "hole_id": hole_id,
                "center_x_px": float(cx),
                "center_y_px": float(cy),
                "diameter_mm": float(chosen_mm),
                "diameter_px": float(chosen_px or 0.0),
                "mic_mm": mic_mm,
                "fit_mm": fit_mm,
            })
            ok += 1
        self.lbl_s4.setText(
            f"{ok}/{len(targets)} lubang terukur (metode: {self.method})"
        )

    def _set_row(self, row, hole_id, cx, cy, d_mm, other_mm, nominal, status):
        items = [
            hole_id,
            f"({cx:.0f}, {cy:.0f})",
            f"{d_mm:.4f}" if d_mm is not None else "-",
            f"{other_mm:.4f}" if other_mm is not None else "-",
            f"{nominal:.3f}" if nominal else "",
            status,
        ]
        for c, v in enumerate(items):
            item = QTableWidgetItem(v)
            if c != 4:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, c, item)

    # ── S5 ───────────────────────────────────────────────────────────
    def _save_run(self) -> None:
        profile = self.ctx.controller.get_active_profile()
        measured = [r for r in self.results if "diameter_mm" in r]
        if not measured:
            QMessageBox.information(self, "Simpan", "Belum ada hasil S4.")
            return
        tol = self.spn_tol.value()
        holes_out = []
        skipped = 0
        for r in measured:
            row = next(
                i for i in range(self.table.rowCount())
                if self.table.item(i, 0).text() == r["hole_id"]
            )
            nom_item = self.table.item(row, 4)
            try:
                nominal = float(nom_item.text()) if nom_item else 0.0
            except ValueError:
                nominal = 0.0
            if nominal <= 0:
                skipped += 1
                continue
            delta = r["diameter_mm"] - nominal
            holes_out.append(HoleMeasurement(
                hole_id=r["hole_id"],
                hole_name=r["hole_id"],
                nominal_mm=nominal,
                measured_mm=r["diameter_mm"],
                delta_mm=delta,
                center_x_px=r["center_x_px"],
                center_y_px=r["center_y_px"],
                diameter_px=r["diameter_px"],
                status="PASS" if abs(delta) <= tol else "FAIL",
                subpixel_method="MIC" if self.method == "MIC" else "Sobel_Parabola",
            ))
        if not holes_out:
            QMessageBox.warning(
                self, "Simpan",
                "Isi kolom Nominal (mm) minimal untuk satu lubang dulu.",
            )
            return
        now = datetime.now()
        run = MeasurementRun(
            run_id=f"RUN_{now.strftime('%Y%m%d_%H%M%S')}",
            timestamp=now.isoformat(timespec="seconds"),
            plate_id=(
                self.registration.get("registration_id", "PLATE_UI3")
                if self.registration else "PLATE_UI3"
            ),
            plate_name=self.edt_plate.text().strip() or "Plat UI",
            model=self.model_name,
            resolution=f"{self.image.shape[1]}x{self.image.shape[0]}",
            height_profile=profile.height_label if profile else "-",
            calibration_profile_id=profile.profile_id if profile else "-",
            tolerance_mm=tol,
            holes=holes_out,
        )
        path = self.ctx.storage.save_run(run)
        msg = (
            f"Tersimpan: {path.name} | {len(holes_out)} lubang"
            f" | Bias {run.bias_mm:+.4f} | MAE {run.mae_mm:.4f}"
            f" | SD {run.sd_mm:.4f} | MaxAE {run.max_ae_mm:.4f} mm"
        )
        if skipped:
            msg += f" | {skipped} lubang dilewati (nominal kosong)"
        self.lbl_s5.setText(msg)
