"""Grid Search Worker Thread.

Runs combinatorial metrology experiments across:
1. Binarization methods (Otsu, Adaptive_Gaussian, Triangle, Fixed_Threshold)
2. Subpixel edge algorithms (Sobel_Parabola, Zernike_Moments, Gradient_Interpolation, etc.)
3. Super-resolution models (RAW, Bicubic, EDSR, NLSN, SwinIR, HAN, Real-ESRGAN, etc.)

Emits progress and result signals to keep the PySide6 UI responsive.
"""

from typing import List, Dict, Optional
import time
import uuid
from datetime import datetime
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.metrology_algorithms import (
    apply_binarization,
    extract_subpixel_points,
    fit_circle_least_squares,
    find_best_hole_contour,
)
from core.storage import HoleMeasurement, MeasurementRun


class GridSearchWorker(QThread):
    """Executes combinatorial metrology grid search in the background."""

    progress = Signal(int, int, str)  # current, total, status_message
    run_finished = Signal(object)     # MeasurementRun
    finished_all = Signal(list, str)  # List[MeasurementRun], export_csv_path
    error_occurred = Signal(str)

    def __init__(
        self,
        frame: np.ndarray,
        registration: Dict,
        calib_profile: object,
        selected_binarizations: List[str],
        selected_subpixels: List[str],
        selected_models: List[str],
        tolerance: float,
        sr_controller: object,
        storage: object,
        camera_config: Dict,
        parent=None,
    ):
        super().__init__(parent)
        self.frame = frame.copy()
        self.registration = registration
        self.calib_profile = calib_profile
        self.bin_methods = list(selected_binarizations)
        self.sub_methods = list(selected_subpixels)
        self.sr_models = list(selected_models)
        self.tolerance = float(tolerance)
        self.sr = sr_controller
        self.storage = storage
        self.camera_config = dict(camera_config)
        self._is_cancelled = False

    def cancel(self):
        """Request worker cancellation."""
        self._is_cancelled = True

    def run(self):
        try:
            total_combinations = len(self.bin_methods) * len(self.sub_methods) * len(self.sr_models)
            if total_combinations == 0:
                self.error_occurred.emit("No algorithm combinations selected.")
                return

            holes = self.registration.get("holes", [])
            if not holes:
                self.error_occurred.emit("No holes registered on the active plate.")
                return

            # CalibrationProfile stores H as a JSON-serializable Python list.
            # OpenCV perspectiveTransform requires a NumPy 3x3 matrix.
            if self.calib_profile.H is None:
                raise ValueError(
                    f"Bound calibration profile '{self.calib_profile.profile_id}' has no homography (H)."
                )
            try:
                H = np.asarray(self.calib_profile.H, dtype=np.float64).reshape(3, 3)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Bound calibration profile '{self.calib_profile.profile_id}' has an invalid homography: {exc}"
                ) from exc

            if not np.isfinite(H).all():
                raise ValueError(
                    f"Bound calibration profile '{self.calib_profile.profile_id}' contains non-finite homography values."
                )

            scale_fallback = self.calib_profile.scale_mm_per_px
            prof_id = self.calib_profile.profile_id
            height_lbl = self.calib_profile.height_label

            plate_id = self.registration.get("registration_id", "PLATE_01")
            plate_name = self.registration.get("plate_name", plate_id)

            img_h, img_w = self.frame.shape[:2]
            res_str = f"{img_w}x{img_h}"

            # Prepare timestamped grid search CSV export
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            grid_csv_path = self.storage.results_dir / f"grid_search_{timestamp_str}.csv"

            # Pre-crop hole bounding boxes from undistorted frame
            hole_patches = []
            for r, h_data in enumerate(holes):
                hid = h_data.get("hole_id", f"H{r+1:02d}")
                hname = h_data.get("name", hid)
                nom = float(h_data.get("nominal_mm", 10.0))
                center = h_data.get("center", [img_w / 2.0, img_h / 2.0])
                size_px = float(h_data.get("size", 100.0))

                raw_cx, raw_cy = float(center[0]), float(center[1])
                raw_radius = max(10.0, size_px / 2.0)
                K = np.asarray(self.calib_profile.camera_matrix, dtype=np.float64)
                D = np.asarray(self.calib_profile.dist_coeffs, dtype=np.float64)
                angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
                raw_ring = np.column_stack((raw_cx + raw_radius * np.cos(angles),
                                            raw_cy + raw_radius * np.sin(angles))).astype(np.float32).reshape(-1, 1, 2)
                undistorted_ring = cv2.undistortPoints(raw_ring, K, D, P=K).reshape(-1, 2)
                undistorted_center = cv2.undistortPoints(
                    np.array([[[raw_cx, raw_cy]]], dtype=np.float32), K, D, P=K).reshape(2)
                cx, cy = float(undistorted_center[0]), float(undistorted_center[1])
                radius_px = max(10.0, float(np.mean(np.linalg.norm(
                    undistorted_ring - undistorted_center.reshape(1, 2), axis=1))))
                size_px = radius_px * 2.0
                margin = int(radius_px * 1.5)

                x1 = max(0, int(cx - margin))
                y1 = max(0, int(cy - margin))
                x2 = min(img_w, int(cx + margin))
                y2 = min(img_h, int(cy + margin))

                crop = self.frame[y1:y2, x1:x2]
                hole_patches.append({
                    "id": hid,
                    "name": hname,
                    "nom": nom,
                    "cx": cx,
                    "cy": cy,
                    "size_px": size_px,
                    "x1": x1,
                    "y1": y1,
                    "crop": crop,
                })

            all_runs = []
            current_step = 0

            # ── Combinatorial Loop ──────────────────────────────────
            for model_name in self.sr_models:
                if self._is_cancelled:
                    break

                # 1. Apply SR to hole crops once per model
                sr_scale = 1 if model_name == "RAW" else 4
                sr_crops = []
                for hp in hole_patches:
                    if hp["crop"].size == 0:
                        sr_crops.append(None)
                    else:
                        sr_crop = self.sr.apply_sr(hp["crop"], model_name)
                        sr_crops.append(sr_crop)

                for bin_m in self.bin_methods:
                    if self._is_cancelled:
                        break

                    for sub_m in self.sub_methods:
                        if self._is_cancelled:
                            break

                        current_step += 1
                        msg = f"Testing [{current_step}/{total_combinations}]: {model_name} | {bin_m} | {sub_m}"
                        self.progress.emit(current_step, total_combinations, msg)

                        meas_list = []
                        deltas = []

                        for idx, hp in enumerate(hole_patches):
                            sr_crop = sr_crops[idx]
                            if sr_crop is None:
                                continue

                            x1, y1 = hp["x1"], hp["y1"]
                            nom = hp["nom"]

                            # Convert to grayscale
                            if len(sr_crop.shape) == 3:
                                gray_crop = cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
                            else:
                                gray_crop = sr_crop

                            # A. Binarization
                            binary_crop = apply_binarization(gray_crop, method=bin_m)

                            # B. Best contour extraction
                            best_cnt = find_best_hole_contour(binary_crop, min_area=30.0)

                            measured_d_mm = 0.0
                            if best_cnt is not None:
                                # C. Subpixel point extraction
                                sub_pts = extract_subpixel_points(gray_crop, best_cnt, method=sub_m)
                                if len(sub_pts) >= 5:
                                    # Inverse map from SR crop to full-frame undistorted coordinates
                                    u_full = x1 + sub_pts[:, 0] / float(sr_scale)
                                    v_full = y1 + sub_pts[:, 1] / float(sr_scale)
                                    pts_full = np.column_stack([u_full, v_full]).astype(np.float32).reshape(-1, 1, 2)

                                    # Perspective transform via Planar Homography H
                                    pts_mm = cv2.perspectiveTransform(pts_full, H).reshape(-1, 2)

                                    # Least-squares circle fit
                                    fit_res = fit_circle_least_squares(pts_mm)
                                    if fit_res is not None:
                                        measured_d_mm = float(fit_res["diameter"])

                            # Fallback if fit failed
                            if measured_d_mm <= 0.0:
                                measured_d_mm = hp["size_px"] * scale_fallback

                            delta_d = measured_d_mm - nom
                            deltas.append(delta_d)
                            status = "PASS" if abs(delta_d) <= self.tolerance else "FAIL"

                            hm = HoleMeasurement(
                                hole_id=hp["id"],
                                hole_name=hp["name"],
                                nominal_mm=nom,
                                measured_mm=measured_d_mm,
                                delta_mm=delta_d,
                                center_x_px=hp["cx"],
                                center_y_px=hp["cy"],
                                diameter_px=hp["size_px"],
                                status=status,
                                binarization_method=bin_m,
                                subpixel_method=sub_m,
                            )
                            meas_list.append(hm)

                        # Aggregate metrics for this combination
                        if deltas:
                            bias = float(np.mean(deltas))
                            mae = float(np.mean(np.abs(deltas)))
                            sd = float(np.std(deltas))
                            max_ae = float(np.max(np.abs(deltas)))
                        else:
                            bias = mae = sd = max_ae = 0.0

                        run_id = f"GRID_{uuid.uuid4().hex[:8].upper()}"
                        run = MeasurementRun(
                            run_id=run_id,
                            timestamp=datetime.now().isoformat(timespec="seconds"),
                            plate_id=plate_id,
                            plate_name=plate_name,
                            model=model_name,
                            binarization_method=bin_m,
                            subpixel_method=sub_m,
                            resolution=res_str,
                            height_profile=height_lbl,
                            calibration_profile_id=prof_id,
                            tolerance_mm=self.tolerance,
                            holes=meas_list,
                            camera_settings=self.camera_config,
                            bias_mm=bias,
                            mae_mm=mae,
                            sd_mm=sd,
                            max_ae_mm=max_ae,
                        )

                        # Save to master storage
                        self.storage.save_run(run)
                        all_runs.append(run)
                        self.run_finished.emit(run)

            # Export combined grid search CSV
            if all_runs:
                self._export_grid_summary_csv(all_runs, grid_csv_path)

            self.finished_all.emit(all_runs, str(grid_csv_path))

        except Exception as exc:
            self.error_occurred.emit(f"Grid search error: {str(exc)}")

    def _export_grid_summary_csv(self, runs: List[MeasurementRun], out_path):
        """Export grid search results with both summary matrix and per-hole rows."""
        import csv

        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            # Section 1: Summary Ranking Table
            writer.writerow(["# GRID SEARCH EXPERIMENT SUMMARY RANKING"])
            writer.writerow([
                "Rank", "Model", "Binarization", "Subpixel Method",
                "Holes", "Bias (mm)", "MAE (mm)", "SD (mm)", "MaxAE (mm)",
                "Pass Count", "Total Count", "Pass Rate (%)"
            ])

            # Sort runs by MAE ascending
            sorted_runs = sorted(runs, key=lambda r: r.mae_mm)
            for rank, r in enumerate(sorted_runs, start=1):
                pass_count = sum(1 for h in r.holes if h.status == "PASS")
                tot_count = len(r.holes)
                pass_rate = (pass_count / tot_count * 100.0) if tot_count > 0 else 0.0
                writer.writerow([
                    rank,
                    r.model,
                    r.binarization_method,
                    r.subpixel_method,
                    tot_count,
                    f"{r.bias_mm:+.4f}",
                    f"{r.mae_mm:.4f}",
                    f"{r.sd_mm:.4f}",
                    f"{r.max_ae_mm:.4f}",
                    pass_count,
                    tot_count,
                    f"{pass_rate:.1f}%",
                ])

            writer.writerow([])
            writer.writerow(["# DETAILED PER-HOLE MEASUREMENTS"])
            writer.writerow([
                "Run ID", "Model", "Binarization", "Subpixel Method",
                "Hole ID", "Hole Name", "Nominal mm", "Measured mm",
                "Delta mm", "Tolerance mm", "Status"
            ])
            for r in runs:
                for h in r.holes:
                    writer.writerow([
                        r.run_id,
                        r.model,
                        r.binarization_method,
                        r.subpixel_method,
                        h.hole_id,
                        h.hole_name,
                        f"{h.nominal_mm:.3f}",
                        f"{h.measured_mm:.4f}",
                        f"{h.delta_mm:+.4f}",
                        f"{r.tolerance_mm:.3f}",
                        h.status,
                    ])

