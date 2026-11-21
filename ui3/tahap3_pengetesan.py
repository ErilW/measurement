"""Tahap 3 - Pengetesan.

Dua isi:
1. Evaluasi run tersimpan: tabel semua MeasurementRun dari Storage
   beserta Bias / MAE / SD / MaxAE yang dihitung Storage saat simpan.
   Ini bahan perbandingan antar model (RAW vs Bicubic vs SR) dan
   antar resolusi untuk Bab 4.
2. Tes matematika otomatis: menjalankan fungsi test_* dari tiga file
   tes yang memang tes unit beneran (circle fitting, homografi,
   intrinsik). File test_* lain di repo adalah skrip diagnostik
   interaktif, ditandai apa adanya, tidak dijalankan di sini.
"""

import importlib.util
import sys
from pathlib import Path

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

UNIT_TEST_FILES = [
    "test_circle_fitting.py",
    "test_homography_math.py",
    "test_intrinsic_math.py",
]
DIAGNOSTIC_FILES = [
    "test_edge_definition_sensitivity.py",
    "test_intrinsic_calibration.py",
    "test_local_metric_validation.py",
    "test_object_measurement.py",
    "test_pipeline_integration.py",
    "test_planar_calibration.py",
    "test_spatial_calibration.py",
    "test_subpixel_1d.py",
    "test_subpixel_analytical.py",
]


class Tahap3Pengetesan(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.ctx = ctx

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Tahap 3 - Pengetesan</b>"))

        lay.addWidget(QLabel("Run pengukuran tersimpan (dari Tahap 2, S5):"))
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            ["Run", "Waktu", "Plat", "Model", "Resolusi",
             "Bias", "MAE", "SD", "MaxAE"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.btn_refresh = QPushButton("Segarkan Run")
        self.btn_refresh.clicked.connect(self.refresh_runs)
        self.btn_tests = QPushButton("Jalankan Tes Matematika")
        self.btn_tests.clicked.connect(self._run_unit_tests)
        row.addWidget(self.btn_refresh)
        row.addWidget(self.btn_tests)
        row.addStretch(1)
        lay.addLayout(row)

        self.txt_tests = QTextEdit()
        self.txt_tests.setReadOnly(True)
        self.txt_tests.setMaximumHeight(170)
        self.txt_tests.setPlaceholderText(
            "Hasil tes matematika tampil di sini."
        )
        lay.addWidget(self.txt_tests)

        self.refresh_runs()

    # ------------------------------------------------------------------
    def refresh_runs(self) -> None:
        runs = self.ctx.storage.load_all_runs()
        self.table.setRowCount(len(runs))
        for r, run in enumerate(runs):
            values = [
                run.run_id,
                run.timestamp,
                run.plate_name,
                run.model,
                run.resolution,
                f"{run.bias_mm:+.4f}",
                f"{run.mae_mm:.4f}",
                f"{run.sd_mm:.4f}",
                f"{run.max_ae_mm:.4f}",
            ]
            for c, v in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))

    # ------------------------------------------------------------------
    def _run_unit_tests(self) -> None:
        root = Path(self.ctx.root_dir)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        lines = []
        total_pass = total_fail = 0
        for name in UNIT_TEST_FILES:
            path = root / name
            spec = importlib.util.spec_from_file_location(
                f"ui3test_{path.stem}", path
            )
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
            except Exception as exc:  # impor gagal: laporkan apa adanya
                lines.append(f"{name}: GAGAL IMPOR ({type(exc).__name__}: {exc})")
                total_fail += 1
                continue
            fns = [
                getattr(mod, n) for n in dir(mod)
                if n.startswith("test_") and callable(getattr(mod, n))
            ]
            npass = 0
            for fn in fns:
                try:
                    fn()
                    npass += 1
                except Exception as exc:
                    lines.append(f"  GAGAL {name}::{fn.__name__}: {exc}")
            total_pass += npass
            total_fail += len(fns) - npass
            lines.append(f"{name}: {npass}/{len(fns)} lulus")
        lines.append(
            f"TOTAL: {total_pass} lulus, {total_fail} gagal "
            f"(dari {len(UNIT_TEST_FILES)} file tes unit)"
        )
        lines.append(
            "Tidak dijalankan (skrip diagnostik interaktif, bukan tes "
            "otomatis): " + ", ".join(DIAGNOSTIC_FILES)
        )
        self.txt_tests.setPlainText("\n".join(lines))
