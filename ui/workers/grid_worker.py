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
from core.plate_detection import detect_plate_and_holes, map_reference_holes_to_live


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

            if self.calib_profile.H is None:
                raise ValueError(
                    f"Bound calibration profile '{self.calib_profile.profile_id}' has no homography (H)."
                )
            H = np.asarray(self.calib_profile.H, dtype=np.float64).reshape(3, 3)
            K = np.asarray(self.calib_profile.camera_matrix, dtype=np.float64).reshape(3, 3)
            D = np.asarray(self.calib_profile.dist_coeffs, dtype=np.float64).reshape(-1)
            if not (np.isfinite(H).all() and np.isfinite(K).all() and np.isfinite(D).all()):
                raise ValueError("Bound calibration contains non-finite K, D, or H values.")

            prof_id = self.calib_profile.profile_id
            height_lbl = self.calib_profile.height_label
            plate_id = self.registration.get("registration_id", "PLATE_01")
            plate_name = self.registration.get("plate_name", plate_id)

            # Use the same plate silhouette and hole-blob detector as Register Plate
            # and Single Run. Map registered identities onto live blobs, never stale pixels.
            img_h, img_w = self.frame.shape[:2]
            res_str = f"{img_w}x{img_h}"
            detection_cfg = self.registration.get("detection_parameters", {})
            detection = detect_plate_and_holes(
                self.frame,
                min_area=float(detection_cfg.get("min_area", 30.0)),
                max_area=float(detection_cfg.get("max_area", 2000000.0)),
            )
            if detection["plate_contour"] is None:
                self.error_occurred.emit(
                    "Live plate silhouette detection failed; grid search was not run."
                )
                return
            projected_centers = map_reference_holes_to_live(
                self.registration, detection["plate_contour"]
            )
            if projected_centers is None or len(projected_centers) != len(holes):
                self.error_occurred.emit(
                    "Registration plate geometry cannot be mapped to the live plate. "
                    "Re-register the plate before grid search."
                )
                return

            live_blobs = detection["holes"]
            available = set(range(len(live_blobs)))
            matched = {}
            for index, expected in enumerate(projected_centers):
                if not available:
                    matched[index] = None
                    continue
                nearest = min(
                    available,
                    key=lambda j: float(np.hypot(
                        live_blobs[j]["center"][0] - expected[0],
                        live_blobs[j]["center"][1] - expected[1]
                    ))
                )
                expected_size = float(
                    holes[index].get("size", live_blobs[nearest]["size"])
                )
                distance = float(np.hypot(
                    live_blobs[nearest]["center"][0] - expected[0],
                    live_blobs[nearest]["center"][1] - expected[1]
                ))
                if distance <= max(12.0, expected_size * 0.65):
                    matched[index] = live_blobs[nearest]
                    available.remove(nearest)
                else:
                    matched[index] = None

            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            grid_csv_path = self.storage.results_dir / f"grid_search_{timestamp_str}.csv"

            hole_patches = []
            for r, h_data in enumerate(holes):
                hid = h_data.get("hole_id", f"H{r+1:02d}")
                hname = h_data.get("name", hid)
                nom = float(h_data.get("nominal_mm", 10.0))
                blob = matched.get(r)
                if blob is None:
                    hole_patches.append({
                        "id": hid, "name": hname, "nom": nom,
                        "cx": float(projected_centers[r][0]),
                        "cy": float(projected_centers[r][1]),
                        "size_px": float(h_data.get("size", 0.0)),
                        "x1": 0, "y1": 0, "expected_local_center": (0.0, 0.0),
                        "crop": None,
                    })
                    continue

                raw_cx, raw_cy = map(float, blob["center"])
                size_px = float(blob["size"])
                raw_radius = max(5.0, size_px / 2.0)
                margin = max(12, int(np.ceil(raw_radius * 1.5)))
                x1 = max(0, int(np.floor(raw_cx - margin)))
                y1 = max(0, int(np.floor(raw_cy - margin)))
                x2 = min(img_w, int(np.ceil(raw_cx + margin)))
                y2 = min(img_h, int(np.ceil(raw_cy + margin)))
                crop = self.frame[y1:y2, x1:x2]
                hole_patches.append({
                    "id": hid, "name": hname, "nom": nom,
                    "cx": raw_cx, "cy": raw_cy, "size_px": size_px,
                    "x1": x1, "y1": y1,
                    "expected_local_center": (raw_cx - x1, raw_cy - y1),
                    "crop": crop,
                })

            all_runs = []
            current_step = 0

            for model_name in self.sr_models:
                if self._is_cancelled:
                    break

                sr_scale = 1 if model_name == "RAW" else 4
                # Satu panggilan batch per model: engine resmi memuat
                # bobot sekali untuk semua crop. Kegagalan model
                # dilaporkan terbuka dan crop model itu ditandai tidak
                # valid, BUKAN diganti bicubic diam-diam.
                sr_crops = [None] * len(hole_patches)
                batch = {}
                for i, hp in enumerate(hole_patches):
                    if hp["crop"] is not None and hp["crop"].size:
                        batch[f"crop_{i}.png"] = hp["crop"]
                if batch:
                    try:
                        done = self.sr.apply_sr_batch(batch, model_name)
                        for key, img in done.items():
                            sr_crops[int(key[5:-4])] = img
                    except Exception as exc:
                        self.progress.emit(
                            current_step, total_combinations,
                            f"ERROR model {model_name}: {exc}",
                        )

                for bin_m in self.bin_methods:
                    if self._is_cancelled:
                        break

                    for sub_m in self.sub_methods:
                        if self._is_cancelled:
                            break

                        current_step += 1
                        msg = (
                            f"Testing [{current_step}/{total_combinations}]: "
                            f"{model_name} | {bin_m} | {sub_m}"
                        )
                        self.progress.emit(current_step, total_combinations, msg)

                        meas_list = []
                        deltas = []

                        for idx, hp in enumerate(hole_patches):
                            sr_crop = sr_crops[idx]
                            nom = hp["nom"]
                            measured_d_mm = 0.0
                            valid_measurement = False

                            if sr_crop is not None and sr_crop.size:
                                try:
                                    gray_crop = (
                                        cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
                                        if len(sr_crop.shape) == 3 else sr_crop
                                    )
                                    binary_crop = apply_binarization(gray_crop, method=bin_m)
                                    expected_center = (
                                        hp["expected_local_center"][0] * sr_scale,
                                        hp["expected_local_center"][1] * sr_scale,
                                    )
                                    best_cnt = find_best_hole_contour(
                                        binary_crop,
                                        min_area=30.0,
                                        expected_center=expected_center,
                                        expected_diameter=hp["size_px"] * sr_scale,
                                    )

                                    if best_cnt is not None:
                                        sub_pts = extract_subpixel_points(
                                            gray_crop, best_cnt, method=sub_m
                                        )
                                        if len(sub_pts) >= 5:
                                            raw_u = hp["x1"] + sub_pts[:, 0] / float(sr_scale)
                                            raw_v = hp["y1"] + sub_pts[:, 1] / float(sr_scale)
                                            pts_raw = np.column_stack([raw_u, raw_v]).astype(
                                                np.float32
                                            ).reshape(-1, 1, 2)
                                            pts_undistorted = cv2.undistortPoints(
                                                pts_raw, K, D, P=K
                                            )
                                            pts_mm = cv2.perspectiveTransform(
                                                pts_undistorted, H
                                            ).reshape(-1, 2)
                                            fit_res = fit_circle_least_squares(pts_mm)
                                            if fit_res is not None and np.isfinite(fit_res["diameter"]):
                                                measured_d_mm = float(fit_res["diameter"])
                                                valid_measurement = measured_d_mm > 0.0
                                except Exception as exc:
                                    self.error_occurred.emit(
                                        f"{hp['id']} failed for {model_name}/{bin_m}/{sub_m}: {exc}"
                                    )
                                    return

                            if valid_measurement:
                                delta_d = measured_d_mm - nom
                                deltas.append(delta_d)
                                status = "PASS" if abs(delta_d) <= self.tolerance else "FAIL"
                            else:
                                # Never report the registered pixel diameter as a
                                # measured value when contour extraction fails.
                                delta_d = float("nan")
                                status = "INVALID"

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
                        self.storage.save_run(run)
                        all_runs.append(run)
                        self.run_finished.emit(run)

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

