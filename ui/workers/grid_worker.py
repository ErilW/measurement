"""Grid search worker: SR model x stage-4 battery method matrix.

The matrix mirrors the single-run inspection flow exactly: detect
the plate on the ORIGINAL frame, assign registration IDs (canonical
rectified matching when available), crop each hole from the original
image, run ONE SR batch per model, then measure every crop with the
mission stage-4 battery (core.stage4_battery, a mechanical copy of
the full-grid mission battery). One MeasurementRun is emitted per
(model, method) combination with Bias/MAE/SD/MaxAE computed against
the registration nominals.

The old binarization x subpixel axes are gone: Eril removed them
from the measurement flow, and the battery's own parameter sweep +
stagnation pick replaces them.
"""

import csv
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.plate_detection import (
    assign_ids_canonical,
    assign_registered_ids,
    detect_holes_rectified,
    detect_plate_and_holes,
    rectify_plate,
    transfer_ids_to_live,
)
from core.stage4_battery import BATTERY_METHODS, measure_battery
from core.storage import HoleMeasurement, MeasurementRun


class GridSearchWorker(QThread):
    """Executes the model x stage-4-method grid in the background."""

    progress = Signal(int, int, str)  # current, total, status_message
    run_finished = Signal(object)     # MeasurementRun
    finished_all = Signal(list, str)  # List[MeasurementRun], export_csv_path
    error_occurred = Signal(str)

    def __init__(
        self,
        frame: np.ndarray,
        registration: Dict,
        scale_mm_per_px: float,
        height_label: str,
        calibration_profile_id: str,
        selected_methods: List[str],
        selected_models: List[str],
        tolerance: float,
        sr_controller: object,
        storage: object,
        parent=None,
    ):
        super().__init__(parent)
        self.frame = frame.copy()
        self.registration = registration
        self.scale = float(scale_mm_per_px)
        self.height_label = height_label
        self.calibration_profile_id = calibration_profile_id
        self.methods = [m for m in BATTERY_METHODS if m in selected_methods]
        self.sr_models = list(selected_models)
        self.tolerance = float(tolerance)
        self.sr = sr_controller
        self.storage = storage
        self._is_cancelled = False
        self.model_errors: List[str] = []

    def cancel(self):
        """Request worker cancellation."""
        self._is_cancelled = True

    # ------------------------------------------------------------------
    def _assignments(self):
        """Detect holes and assign registration IDs (inspect's logic)."""
        reg = self.registration
        cfg = reg.get("detection_parameters", {})
        min_area = float(cfg.get("min_area", 30.0))
        max_area = float(cfg.get("max_area", 2000000.0))
        detection = detect_plate_and_holes(
            self.frame, min_area=min_area, max_area=max_area
        )
        if not detection["holes"]:
            raise RuntimeError(
                detection["error"] or "Tidak ada lubang terdeteksi pada gambar ini."
            )
        assignments = None
        if reg.get("canonical") and reg.get("canonical_size") \
                and detection["plate_contour"] is not None:
            W, H = (int(v) for v in reg["canonical_size"])
            warped, M, _ = rectify_plate(
                self.frame, detection["plate_contour"], out_size=(W, H)
            )
            if warped is not None:
                aligned = detect_holes_rectified(warped, min_area, max_area)
                canon = assign_ids_canonical(reg, aligned, W, H)
                transferred = transfer_ids_to_live(
                    reg, canon, M, detection["holes"]
                )
                if transferred is not None:
                    assignments = transferred["assignments"]
        if assignments is None:
            assignments = assign_registered_ids(reg, detection)["assignments"]
        return detection, assignments

    def _crops(self, detection, assignments):
        img_h, img_w = self.frame.shape[:2]
        crops = {}
        for entry in assignments:
            if entry["live_index"] is None:
                continue
            blob = detection["holes"][entry["live_index"]]
            cx, cy = map(float, blob["center"])
            rad = max(5.0, float(blob["radius"]))
            margin = rad * 1.6 + 10.0
            x1 = max(0, int(np.floor(cx - margin)))
            y1 = max(0, int(np.floor(cy - margin)))
            x2 = min(img_w, int(np.ceil(cx + margin)))
            y2 = min(img_h, int(np.ceil(cy + margin)))
            crop = self.frame[y1:y2, x1:x2]
            if crop.size and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                crops[entry["hole_id"]] = (entry, blob, crop)
        return crops

    # ------------------------------------------------------------------
    def run(self):
        try:
            detection, assignments = self._assignments()
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            self.finished_all.emit([], "")
            return
        crops = self._crops(detection, assignments)
        if not crops:
            self.error_occurred.emit("Tidak ada crop lubang yang bisa diukur.")
            self.finished_all.emit([], "")
            return

        img_h, img_w = self.frame.shape[:2]
        total = len(self.sr_models) * len(self.methods)
        done = 0
        runs: List[MeasurementRun] = []
        model_errors = self.model_errors

        for model in self.sr_models:
            if self._is_cancelled:
                break
            crops_in = {hid: c[2] for hid, c in crops.items()}
            try:
                sr_crops = self.sr.apply_sr_batch(crops_in, model)
            except Exception as exc:
                model_errors.append(f"{model}: {str(exc)[-300:]}")
                done += len(self.methods)
                self.progress.emit(done, total, f"Model {model} GAGAL, dilewati.")
                continue

            # Measure every crop once per model: one battery sweep per
            # crop yields all 9 methods.
            per_hole = {}  # hole_id -> {method: d_mm}
            for hid, (entry, blob, crop0) in crops.items():
                if self._is_cancelled:
                    break
                sr_crop = sr_crops[hid]
                factor = sr_crop.shape[1] / float(crop0.shape[1])
                gray = (
                    cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
                    if sr_crop.ndim == 3 else sr_crop
                )
                try:
                    results = measure_battery(
                        gray, factor, self.scale / factor
                    )
                except Exception:
                    continue
                per_hole[hid] = {
                    m: (d / factor * self.scale)
                    for m, (d, _pick, _st) in results.items()
                }

            for method in self.methods:
                if self._is_cancelled:
                    break
                done += 1
                self.progress.emit(
                    done, total, f"{model} x {method} selesai."
                )
                holes: List[HoleMeasurement] = []
                deltas = []
                for hid, (entry, blob, _c) in crops.items():
                    d_mm = per_hole.get(hid, {}).get(method, float("nan"))
                    if d_mm is None or not np.isfinite(d_mm) or d_mm <= 0:
                        continue
                    nominal = float(entry["nominal_mm"] or 10.0)
                    delta = d_mm - nominal
                    deltas.append(delta)
                    bcx, bcy = map(float, blob["center"])
                    holes.append(HoleMeasurement(
                        hole_id=entry["hole_id"],
                        hole_name=entry["name"],
                        nominal_mm=nominal,
                        measured_mm=float(d_mm),
                        delta_mm=float(delta),
                        center_x_px=bcx,
                        center_y_px=bcy,
                        diameter_px=float(d_mm / self.scale),
                        status="PASS" if abs(delta) <= self.tolerance else "FAIL",
                        binarization_method="",
                        subpixel_method=method,
                    ))
                if not holes:
                    continue
                arr = np.array(deltas, dtype=np.float64)
                run = MeasurementRun(
                    run_id=uuid.uuid4().hex[:12],
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    plate_id=self.registration.get("registration_id", ""),
                    plate_name=self.registration.get("plate_name", ""),
                    model=model,
                    resolution=f"{img_w}x{img_h}",
                    height_profile=self.height_label,
                    calibration_profile_id=self.calibration_profile_id,
                    tolerance_mm=self.tolerance,
                    binarization_method="",
                    subpixel_method=method,
                    holes=holes,
                    camera_settings={},
                )
                run.bias_mm = float(arr.mean())
                run.mae_mm = float(np.abs(arr).mean())
                run.sd_mm = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                run.max_ae_mm = float(np.abs(arr).max())
                try:
                    self.storage.save_run(run)
                except Exception:
                    pass
                runs.append(run)
                self.run_finished.emit(run)

        csv_path = ""
        if runs:
            csv_path = str(self._export_grid_summary_csv(runs, model_errors))
        if model_errors and not runs:
            self.error_occurred.emit(
                "Semua model gagal:\n" + "\n".join(model_errors)
            )
        elif model_errors:
            self.progress.emit(
                total, total,
                "Sebagian model gagal: " + "; ".join(model_errors),
            )
        self.finished_all.emit(runs, csv_path)

    # ------------------------------------------------------------------
    def _export_grid_summary_csv(self, runs: List[MeasurementRun],
                                 model_errors: List[str] = ()) -> Path:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.storage.results_dir / f"grid_search_{timestamp_str}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "metode_tahap4", "holes", "bias_mm", "mae_mm",
                        "sd_mm", "max_ae_mm", "pass", "pass_rate_pct"])
            for r in sorted(runs, key=lambda x: x.mae_mm):
                npass = sum(1 for h in r.holes if h.status == "PASS")
                w.writerow([
                    r.model, r.subpixel_method, len(r.holes),
                    f"{r.bias_mm:+.4f}", f"{r.mae_mm:.4f}", f"{r.sd_mm:.4f}",
                    f"{r.max_ae_mm:.4f}", npass,
                    f"{(100.0 * npass / len(r.holes)) if r.holes else 0.0:.1f}",
                ])
            w.writerow([])
            w.writerow(["model", "metode_tahap4", "hole_id", "hole_name",
                        "nominal_mm", "measured_mm", "delta_mm", "status"])
            for r in runs:
                for h in r.holes:
                    w.writerow([
                        r.model, r.subpixel_method, h.hole_id, h.hole_name,
                        f"{h.nominal_mm:.3f}", f"{h.measured_mm:.3f}",
                        f"{h.delta_mm:+.3f}", h.status,
                    ])
            if model_errors:
                # Failed models are part of the record: a grid CSV must
                # never look complete while models were skipped.
                w.writerow([])
                w.writerow(["failed_model", "error"])
                for err in model_errors:
                    w.writerow([err.split(":", 1)[0], err])
        return out_path
