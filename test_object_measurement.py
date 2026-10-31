"""
Stage 2 - Baseline Hole Measurement Test Application

Loads the existing planar homography from Stage 1, then measures
one circular hole on the actual laser-cut metal workpiece using
pixel-level contour detection.

Supports live camera and static image modes.
Supports repeated measurement with CSV logging.

Usage:
    python test_object_measurement.py
    python test_object_measurement.py --image path/to/image.jpg
    python test_object_measurement.py --reference_mm 10.000
    python test_object_measurement.py --reference_mm 10.000 --samples 30
    python test_object_measurement.py --debug
"""

import cv2
import argparse
import numpy as np
import json
import os
import csv
import time
import tkinter as tk
from datetime import datetime

from planar_calibration import PlanarCalibration
from zoom_pan import ZoomPanController
from utils import CameraUI
from object_measurement import ObjectMeasurement


# ======================================================================
# Helpers
# ======================================================================

def load_homography(filepath="homography_calibration.json"):
    """Load homography and calibration metadata from JSON."""
    if not os.path.exists(filepath):
        print(f"[ERROR] Calibration file not found: {filepath}")
        return None, None, None
    with open(filepath, "r") as f:
        data = json.load(f)
    H = np.array(data["H"], dtype=np.float64)
    cal_w = data.get("image_width")
    cal_h = data.get("image_height")
    return H, cal_w, cal_h


def verify_resolution(frame_w, frame_h, cal_w, cal_h):
    """Verify that the current frame resolution matches calibration."""
    if cal_w is None or cal_h is None:
        print("[WARNING] Calibration file has no resolution metadata.")
        return True
    if frame_w != cal_w or frame_h != cal_h:
        print(f"[ERROR] Resolution mismatch!")
        print(f"  Calibrated at : {cal_w} x {cal_h}")
        print(f"  Current frame : {frame_w} x {frame_h}")
        print("Measurement cannot proceed. Recalibrate or fix resolution.")
        return False
    return True


def print_measurement(fit, reference_mm=None, label=""):
    """Print a single measurement result to the terminal."""
    if "error" in fit:
        print(f"  [FAILED] {fit['error']}")
        return

    prefix = f"  [{label}] " if label else "  "
    info = fit.get("contour_info", {})

    print()
    print("=" * 50)
    method = fit.get("method", "pixel")
    if method == "subpixel":
        print("STAGE 3 - SUBPIXEL HOLE MEASUREMENT")
    elif method == "compare":
        print("COMPARISON MEASUREMENT")
    else:
        print("STAGE 2 - PIXEL-LEVEL HOLE BASELINE")
    print("=" * 50)

    print()
    print("Feature:")
    print(f"  Method              : {method}")
    print(f"  Boundary points     : {fit['n_points']}")
    
    if "subpixel_metrics" in fit and fit["subpixel_metrics"]:
        m = fit["subpixel_metrics"]
        print(f"  Mean signed disp    : {m.get('mean_signed_disp_px', 0):+.4f} px")
        print(f"  Mean abs disp       : {m.get('mean_abs_disp_px', 0):.4f} px")
        print(f"  Min/Max signed      : {m.get('min_signed_disp_px', 0):+.4f} / {m.get('max_signed_disp_px', 0):+.4f} px")
        print(f"  Moved Inward        : {m.get('pct_inward', 0):.1f} %")
        print(f"  Moved Outward       : {m.get('pct_outward', 0):.1f} %")
        print(f"  Fractional pts      : {m.get('fractional_ratio', 0):.1f} %")
    
    print(f"  Circularity         : {info.get('circularity', 0):.4f}")

    print()
    print("Circle fit:")
    print(f"  Center X            : {fit['center_x_mm']:.4f} mm")
    print(f"  Center Y            : {fit['center_y_mm']:.4f} mm")
    print(f"  Radius              : {fit['radius_mm']:.4f} mm")
    print(f"  Diameter            : {fit['diameter_mm']:.4f} mm")
    print(f"  Radial MAE          : {fit['radial_mae_mm']:.4f} mm")
    print(f"  Radial RMSE         : {fit['radial_rmse_mm']:.4f} mm")
    print(f"  Radial Max          : {fit['radial_max_mm']:.4f} mm")

    print()
    print("Reference:")
    ref = ObjectMeasurement.compare_to_reference(fit["diameter_mm"], reference_mm)
    if ref is not None:
        print(f"  Reference diameter  : {reference_mm:.4f} mm")
        print(f"  Signed error        : {ref['signed_error_mm']:+.4f} mm")
        print(f"  Absolute error      : {ref['absolute_error_mm']:.4f} mm")
        print(f"  Relative error      : {ref['relative_error_pct']:.4f} %")
    else:
        print("  Reference           : N/A")

    print()
    print(f"Processing time       : {fit['total_time_ms']:.2f} ms")


def draw_measurement_overlay(frame, measurer, fit, roi=None):
    """Draw contour, fitted circle, center, and diameter on the frame."""
    if "error" in fit:
        return frame

    vis = frame.copy()

    # Draw ROI rectangle
    if roi is not None:
        rx, ry, rw, rh = roi
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), (255, 255, 0), 2)

    # Draw detected contour (green)
    contour_px = fit["contour_px"].astype(np.int32).reshape(-1, 1, 2)
    cv2.drawContours(vis, [contour_px], -1, (0, 255, 0), 1)
    
    # If subpixel, the contour drawn above is actually the refined one.
    # To draw normals from subpixel_metrics:
    metrics = fit.get("subpixel_metrics", {})
    if "normals_debug" in metrics:
        # The true contour is already green, but let's change subpixel points to magenta
        if fit.get("method") == "subpixel" or fit.get("method") == "compare":
            for pt in fit["contour_px"]:
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 1, (255, 0, 255), -1)
                
        # Draw normals
        for (px, py, nx, ny) in metrics["normals_debug"]:
            px_int, py_int = int(px), int(py)
            dx_int, dy_int = int(px + nx * 5), int(py + ny * 5)
            cv2.line(vis, (px_int, py_int), (dx_int, dy_int), (0, 165, 255), 1)

    # Draw fitted circle projected back to pixel space (cyan)
    circle_px = measurer.generate_fitted_circle_pixels(fit, n_draw_points=720)
    for i in range(len(circle_px)):
        j = (i + 1) % len(circle_px)
        pt1 = (int(circle_px[i, 0]), int(circle_px[i, 1]))
        pt2 = (int(circle_px[j, 0]), int(circle_px[j, 1]))
        cv2.line(vis, pt1, pt2, (255, 255, 0), 2)

    # Draw center
    cx_px, cy_px = measurer.generate_center_pixel(fit)
    cv2.drawMarker(vis, (cx_px, cy_px), (0, 0, 255),
                   cv2.MARKER_CROSS, 20, 2)

    # Draw text (diameter and RMSE)
    text_x = cx_px + 25
    text_y = cy_px - 10
    diam_text = f"D: {fit['diameter_mm']:.3f} mm"
    rmse_text = f"RMSE: {fit['radial_rmse_mm']:.4f} mm"
    cv2.putText(vis, diam_text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(vis, rmse_text, (text_x, text_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return vis


# ======================================================================
# Repeated measurement + CSV
# ======================================================================
def run_repeated_measurement(measurer, get_frame_fn, rois, args,
                             reference_mm=None, flush_count=3,
                             min_interval_ms=100):
    """
    Collect N successful measurements for all ROIs and log to CSV.
    """
    n_samples = args.samples
    n_holes = len(rois)
    all_records = {i: [] for i in range(n_holes)}  # per-hole records
    frame_idx = 0
    attempt = 0
    max_attempts = n_samples * 10
    
    is_compare = (args.method == "compare")

    print()
    print("=" * 50)
    print(f"REPEATED MEASUREMENT: {n_holes} hole(s), {n_samples} samples ...")
    print(f"  Mode           : {args.method}")
    print(f"  Buffer flush   : {flush_count} frames")
    print(f"  Min interval   : {min_interval_ms} ms")
    print("=" * 50)

    last_acquire_time = 0.0
    completed_samples = 0

    while completed_samples < n_samples and attempt < max_attempts:
        attempt += 1

        now = time.perf_counter()
        elapsed_ms = (now - last_acquire_time) * 1000.0
        if elapsed_ms < min_interval_ms:
            time.sleep((min_interval_ms - elapsed_ms) / 1000.0)

        for _ in range(flush_count):
            get_frame_fn()

        last_acquire_time = time.perf_counter()
        acquire_ts = datetime.now().isoformat()
        ok, frame = get_frame_fn()
        if not ok:
            print(f"  Frame grab failed (attempt {attempt})")
            continue

        frame_idx += 1
        all_ok = True
        frame_fits = []

        for hi, roi in enumerate(rois):
            if is_compare:
                fit_px = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method="pixel",
                )
                fit_sub = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method="subpixel",
                )
                if "error" in fit_px or "error" in fit_sub:
                    print(f"  Frame {frame_idx} Hole {hi+1}: FAILED")
                    all_ok = False
                    break
                frame_fits.append((hi, fit_px, fit_sub))
            else:
                fit = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method=args.method,
                )
                if "error" in fit:
                    print(f"  Frame {frame_idx} Hole {hi+1}: FAILED - {fit['error']}")
                    all_ok = False
                    break
                frame_fits.append((hi, fit, None))

        if not all_ok:
            continue

        # Record all holes for this frame
        for fit_tuple in frame_fits:
            if is_compare:
                hi, fit_px, fit_sub = fit_tuple
                delta = fit_sub["diameter_mm"] - fit_px["diameter_mm"]
                rec = {
                    "sample_index": completed_samples + 1,
                    "hole_index": hi + 1,
                    "acquisition_timestamp": acquire_ts,
                    "frame_index": frame_idx,
                    "pixel_diameter_mm": fit_px["diameter_mm"],
                    "subpixel_diameter_mm": fit_sub["diameter_mm"],
                    "delta_diameter_mm": delta,
                    "pixel_radial_rmse_mm": fit_px["radial_rmse_mm"],
                    "subpixel_radial_rmse_mm": fit_sub["radial_rmse_mm"],
                    "pixel_processing_ms": fit_px["total_time_ms"],
                    "subpixel_processing_ms": fit_sub["total_time_ms"],
                }
            else:
                hi, fit, _ = fit_tuple
                rec = {
                    "sample_index": completed_samples + 1,
                    "hole_index": hi + 1,
                    "pipeline": args.pipeline,
                    "method": fit.get("method", "pixel"),
                    "acquisition_timestamp": acquire_ts,
                    "frame_index": frame_idx,
                    "diameter_mm": fit["diameter_mm"],
                    "center_x_mm": fit["center_x_mm"],
                    "center_y_mm": fit["center_y_mm"],
                    "radius_mm": fit["radius_mm"],
                    "radial_mae_mm": fit["radial_mae_mm"],
                    "radial_rmse_mm": fit["radial_rmse_mm"],
                    "radial_max_mm": fit["radial_max_mm"],
                    "n_points": fit["n_points"],
                    "processing_time_ms": fit["total_time_ms"],
                }
                if reference_mm is not None and reference_mm > 0:
                    ref = measurer.compare_to_reference(fit["diameter_mm"], reference_mm)
                    rec["signed_error_mm"] = ref["signed_error_mm"]
                    rec["absolute_error_mm"] = ref["absolute_error_mm"]
            all_records[hi].append(rec)

        completed_samples += 1
        if is_compare:
            parts = "  ".join(f"H{hi+1}(d={fit_sub['diameter_mm']-fit_px['diameter_mm']:.4f})" for hi, fit_px, fit_sub in frame_fits)
        else:
            parts = "  ".join(f"H{hi+1}={fit['diameter_mm']:.4f}" for hi, fit, _ in frame_fits)
        print(f"  Sample {completed_samples:3d}/{n_samples}: {parts}")

    if completed_samples == 0:
        print("[ERROR] No successful measurements collected.")
        return

    # Statistics per hole
    for hi in range(n_holes):
        records = all_records[hi]
        if not records:
            continue
        
        print()
        print("=" * 50)
        print(f"REPEATABILITY SUMMARY - Hole {hi+1}")
        print("=" * 50)
        print(f"  Successful samples  : {len(records)} / {n_samples}")
        
        if is_compare:
            px_diam = np.array([r["pixel_diameter_mm"] for r in records])
            sub_diam = np.array([r["subpixel_diameter_mm"] for r in records])
            delta = np.array([r["delta_diameter_mm"] for r in records])
            
            print()
            print("Pixel:")
            print(f"  Mean diameter       : {np.mean(px_diam):.4f} mm")
            print(f"  Std deviation       : {np.std(px_diam, ddof=1) if len(px_diam)>1 else 0:.4f} mm")
            print(f"  Min/Max/Range       : {np.min(px_diam):.4f} / {np.max(px_diam):.4f} / {np.ptp(px_diam):.4f} mm")
            
            print()
            print("Subpixel:")
            print(f"  Mean diameter       : {np.mean(sub_diam):.4f} mm")
            print(f"  Std deviation       : {np.std(sub_diam, ddof=1) if len(sub_diam)>1 else 0:.4f} mm")
            print(f"  Min/Max/Range       : {np.min(sub_diam):.4f} / {np.max(sub_diam):.4f} / {np.ptp(sub_diam):.4f} mm")
            
            print()
            print("Comparison (Subpixel - Pixel):")
            print(f"  Mean delta          : {np.mean(delta):.4f} mm")
            print(f"  Std deviation delta : {np.std(delta, ddof=1) if len(delta)>1 else 0:.4f} mm")
            print(f"  Min/Max delta       : {np.min(delta):.4f} / {np.max(delta):.4f} mm")
            
        else:
            diameters = np.array([r["diameter_mm"] for r in records])
            times = np.array([r["processing_time_ms"] for r in records])

            print(f"  Mean diameter       : {np.mean(diameters):.4f} mm")
            print(f"  Std deviation       : {np.std(diameters, ddof=1) if len(diameters)>1 else 0:.4f} mm")
            print(f"  Min                 : {np.min(diameters):.4f} mm")
            print(f"  Max                 : {np.max(diameters):.4f} mm")
            print(f"  Range               : {np.ptp(diameters):.4f} mm")

            if reference_mm is not None and reference_mm > 0:
                signed = np.array([r["signed_error_mm"] for r in records])
                absolute = np.array([r["absolute_error_mm"] for r in records])
                print()
                print(f"  Reference           : {reference_mm:.4f} mm")
                print(f"  Mean bias           : {np.mean(signed):+.4f} mm")
                print(f"  MAE                 : {np.mean(absolute):.4f} mm")
                print(f"  RMSE                : {np.sqrt(np.mean(signed**2)):.4f} mm")

            print()
            print(f"  Mean proc time      : {np.mean(times):.2f} ms")

    # Save CSV
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"results/object_measurement_{args.pipeline}_{args.method}_{ts}.csv"

    flat_records = []
    for hi in range(n_holes):
        flat_records.extend(all_records[hi])
    flat_records.sort(key=lambda r: (r["sample_index"], r["hole_index"]))

    if flat_records:
        fieldnames = list(flat_records[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_records)

    # Save companion metadata JSON
    meta_path = csv_path.replace(".csv", "_meta.json")
    meta = {
        "experiment": f"hole_baseline_{args.method}",
        "timestamp": ts,
        "camera_resolution": [args.frame_w, args.frame_h] if hasattr(args, "frame_w") else None,
        "pipeline": args.pipeline,
        "method": args.method,
        "calibration_file": args.calibration,
        "threshold_mode": args.threshold_mode,
        "threshold_value": args.threshold_value,
        "invert": args.invert,
        "gaussian_kernel": args.gaussian_kernel,
        "min_area": args.min_area,
        "max_area": args.max_area,
        "min_circularity": args.min_circularity,
        "rois": [list(r) for r in rois],
        "n_holes": n_holes,
        "reference_mm": reference_mm,
        "n_samples_requested": n_samples,
        "n_samples_collected": completed_samples,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)

    print()
    print(f"CSV saved  : {csv_path}")
    print(f"Meta saved : {meta_path}")


# ======================================================================
# Live camera mode
# ======================================================================

def run_live(args, intrinsic=None):
    """Live camera measurement mode."""
    # Load homography
    H, cal_w, cal_h = load_homography(args.calibration)
    if H is None:
        return

    # Start camera
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUY2'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

    actual_w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {actual_w} x {actual_h}")

    if not verify_resolution(actual_w, actual_h, cal_w, cal_h):
        cam.release()
        return

    args.frame_w = actual_w
    args.frame_h = actual_h

    # Camera UI
    ui = CameraUI(cam)

    # Measurement engine
    measurer = ObjectMeasurement(H)

    # Zoom/Pan
    win_name = "Stage 2 - Hole Measurement"
    zoom_pan = ZoomPanController(window_name=win_name, max_zoom=50.0)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    rois = []       # list of (x, y, w, h)
    last_fits = []  # list of fit dicts, one per ROI

    # Custom ROI selection state (coexists with zoom/pan)
    roi_selecting = False
    roi_drag_start = None   # (x, y) in original-frame coords
    roi_drag_end = None     # (x, y) in original-frame coords
    roi_dragging = False    # True while right-button is held

    def mouse_track(event, x, y, flags, param):
        nonlocal roi_selecting, roi_drag_start, roi_drag_end, roi_dragging

        # Zoom (scroll) and pan (left-drag) always work
        zoom_pan.mouse_callback(event, x, y, flags, param)

        # ROI drawing via right-click drag
        if roi_selecting:
            orig_x, orig_y = zoom_pan.get_original_coordinates(
                x, y, actual_w, actual_h)

            if event == cv2.EVENT_RBUTTONDOWN:
                roi_drag_start = (int(orig_x), int(orig_y))
                roi_drag_end = (int(orig_x), int(orig_y))
                roi_dragging = True
            elif event == cv2.EVENT_MOUSEMOVE and roi_dragging:
                roi_drag_end = (int(orig_x), int(orig_y))
            elif event == cv2.EVENT_RBUTTONUP and roi_dragging:
                roi_drag_end = (int(orig_x), int(orig_y))
                roi_dragging = False

    cv2.setMouseCallback(win_name, mouse_track)

    print()
    print("Controls:")
    print("  S         - Add ROI (enter selection mode)")
    print("  M         - Measure all holes")
    print("  R         - Repeated measurement (N samples)")
    print("  C         - Clear all ROIs")
    print("  Z         - Remove last ROI")
    print("  D         - Toggle debug windows")
    print("  Scroll    - Zoom in/out")
    print("  LMB drag  - Pan")
    print("  RMB drag  - Draw ROI (in selection mode)")
    print("  ENTER     - Confirm ROI (in selection mode)")
    print("  ESC       - Cancel ROI selection")
    print("  Q         - Quit")

    show_debug = args.debug

    while True:
        try:
            ui.update()
        except tk.TclError:
            break

        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Camera grab failed.")
            break
            
        if intrinsic is not None:
            try:
                frame = intrinsic.undistort_image(frame)
            except Exception as e:
                print(f"[ERROR] Undistortion failed: {e}")
                break

        display = frame.copy()

        # Draw all ROIs and their measurement overlays
        for i, roi in enumerate(rois):
            if i < len(last_fits) and last_fits[i] is not None and "error" not in last_fits[i]:
                display = draw_measurement_overlay(display, measurer, last_fits[i], roi)
            else:
                rx, ry, rw, rh = roi
                cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh),
                              (255, 255, 0), 2)
                cv2.putText(display, f"H{i+1}", (rx + 5, ry + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Draw ROI selection preview (while selecting)
        if roi_selecting and roi_drag_start is not None and roi_drag_end is not None:
            cv2.rectangle(display, roi_drag_start, roi_drag_end,
                          (0, 255, 255), 2)

        # Status bar
        if roi_selecting:
            cv2.putText(display, "ROI SELECT: RMB drag | ENTER add | ESC cancel",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            status = f"Holes: {len(rois)}" if rois else "No ROI (press S to add)"
            cv2.putText(display, status, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        # Show diameters summary
        for i, fit in enumerate(last_fits):
            if fit is not None and "error" not in fit:
                cv2.putText(display, f"H{i+1}: {fit['diameter_mm']:.3f} mm",
                            (10, 75 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)

        display = zoom_pan.apply_zoom_and_pan(display)
        cv2.imshow(win_name, display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('s'):
            if not roi_selecting:
                roi_selecting = True
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print(f"\nROI selection mode ON (adding Hole {len(rois)+1}).")
                print("  RMB drag to draw ROI, ENTER to add, ESC to cancel.")
            else:
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print("ROI selection cancelled.")

        elif key == 13:  # ENTER - confirm and ADD ROI
            if roi_selecting and roi_drag_start and roi_drag_end:
                x1, y1 = roi_drag_start
                x2, y2 = roi_drag_end
                rx = max(0, min(x1, x2))
                ry = max(0, min(y1, y2))
                rw = abs(x2 - x1)
                rh = abs(y2 - y1)
                if rw > 5 and rh > 5:
                    rois.append((rx, ry, rw, rh))
                    last_fits = []  # clear stale fits
                    print(f"Hole {len(rois)} added: x={rx}, y={ry}, w={rw}, h={rh}")
                else:
                    print("ROI too small, draw again.")
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
            elif roi_selecting:
                print("Draw an ROI first (right-click drag).")

        elif key == 27:  # ESC - cancel ROI selection
            if roi_selecting:
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print("ROI selection cancelled.")

        elif key == ord('c'):
            rois.clear()
            last_fits.clear()
            print("All ROIs cleared.")

        elif key == ord('z'):
            if rois:
                removed = rois.pop()
                last_fits = []
                print(f"Removed last ROI. {len(rois)} remaining.")
            else:
                print("No ROIs to remove.")

        elif key == ord('m'):
            if not rois:
                print("[WARNING] No ROIs. Press S to add.")
                continue
            
            cv2.imwrite(f"./image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", frame)
            print(f"Image saved: ./image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            
            last_fits = []
            for i, roi in enumerate(rois):
                if args.method == "compare":
                    fit_px = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method="pixel",
                    )
                    fit_sub = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method="subpixel",
                    )
                    
                    print(f"\n--- Hole {i+1} ---")
                    if "error" in fit_px or "error" in fit_sub:
                        print(f"FAILED (px={fit_px.get('error')}, sub={fit_sub.get('error')})")
                        last_fits.append({"error": "Failed in compare mode"})
                    else:
                        print(f"  Pixel D    : {fit_px['diameter_mm']:.4f} mm")
                        print(f"  Subpixel D : {fit_sub['diameter_mm']:.4f} mm")
                        delta = fit_sub['diameter_mm'] - fit_px['diameter_mm']
                        print(f"  Delta D    : {delta:+.4f} mm")
                        
                        fit_sub["method"] = "compare" # hack for drawing
                        last_fits.append(fit_sub)
                else:
                    fit = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method=args.method,
                    )
                    last_fits.append(fit)
                    print(f"\n--- Hole {i+1} ---")
                    print_measurement(fit, args.reference_mm)

            if show_debug and last_fits:
                # Show debug for last hole only
                for fit in last_fits:
                    if "error" not in fit:
                        cv2.imshow("Debug: Binary", fit["debug_binary"])
                        break

        elif key == ord('r'):
            if not rois:
                print("[WARNING] No ROIs. Press S to add.")
                continue

            def get_frame():
                r, f = cam.read()
                if r and intrinsic is not None:
                    f = intrinsic.undistort_image(f)
                return r, f

            run_repeated_measurement(
                measurer, get_frame, rois, args,
                reference_mm=args.reference_mm)

        elif key == ord('d'):
            show_debug = not show_debug
            print(f"Debug windows: {'ON' if show_debug else 'OFF'}")
            if not show_debug:
                try:
                    cv2.destroyWindow("Debug: Grayscale")
                    cv2.destroyWindow("Debug: Binary")
                except:
                    pass

        elif key == ord('x'):
            try:
                import diagnostic_real_edge
                diagnostic_real_edge.run_diagnostics(frame, rois, measurer, args)
            except Exception as e:
                print(f"Diagnostics failed: {e}")

    cam.release()
    cv2.destroyAllWindows()
    try:
        ui.destroy()
    except:
        pass


# ======================================================================
# Static image mode
# ======================================================================

def run_static(args, intrinsic=None):
    """Static image measurement mode."""
    # Load homography
    H, cal_w, cal_h = load_homography(args.calibration)
    if H is None:
        return

    # Load image
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"[ERROR] Could not load image: {args.image}")
        return
        
    if intrinsic is not None:
        try:
            frame = intrinsic.undistort_image(frame)
        except Exception as e:
            print(f"[ERROR] Undistortion failed: {e}")
            return

    img_h, img_w = frame.shape[:2]
    print(f"Image resolution: {img_w} x {img_h}")

    if not verify_resolution(img_w, img_h, cal_w, cal_h):
        return

    args.frame_w = img_w
    args.frame_h = img_h

    # Measurement engine
    measurer = ObjectMeasurement(H)

    # Zoom/Pan
    win_name = "Stage 2 - Hole Measurement (Static)"
    zoom_pan = ZoomPanController(window_name=win_name, max_zoom=50.0)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    rois = []
    last_fits = []

    # Custom ROI selection state (coexists with zoom/pan)
    roi_selecting = False
    roi_drag_start = None
    roi_drag_end = None
    roi_dragging = False

    def mouse_track(event, x, y, flags, param):
        nonlocal roi_selecting, roi_drag_start, roi_drag_end, roi_dragging

        # Zoom (scroll) and pan (left-drag) always work
        zoom_pan.mouse_callback(event, x, y, flags, param)

        # ROI drawing via right-click drag
        if roi_selecting:
            orig_x, orig_y = zoom_pan.get_original_coordinates(
                x, y, img_w, img_h)

            if event == cv2.EVENT_RBUTTONDOWN:
                roi_drag_start = (int(orig_x), int(orig_y))
                roi_drag_end = (int(orig_x), int(orig_y))
                roi_dragging = True
            elif event == cv2.EVENT_MOUSEMOVE and roi_dragging:
                roi_drag_end = (int(orig_x), int(orig_y))
            elif event == cv2.EVENT_RBUTTONUP and roi_dragging:
                roi_drag_end = (int(orig_x), int(orig_y))
                roi_dragging = False

    cv2.setMouseCallback(win_name, mouse_track)

    print()
    print("Controls:")
    print("  S         - Add ROI (enter selection mode)")
    print("  M         - Measure all holes")
    print("  R         - Repeated measurement (N samples from same image)")
    print("  C         - Clear all ROIs")
    print("  Z         - Remove last ROI")
    print("  D         - Toggle debug windows")
    print("  Scroll    - Zoom in/out")
    print("  LMB drag  - Pan")
    print("  RMB drag  - Draw ROI (in selection mode)")
    print("  ENTER     - Confirm ROI (in selection mode)")
    print("  ESC       - Cancel ROI selection")
    print("  Q         - Quit")

    show_debug = args.debug

    while True:
        display = frame.copy()

        # Draw all ROIs and their measurement overlays
        for i, roi in enumerate(rois):
            if i < len(last_fits) and last_fits[i] is not None and "error" not in last_fits[i]:
                display = draw_measurement_overlay(display, measurer, last_fits[i], roi)
            else:
                rx, ry, rw, rh = roi
                cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh),
                              (255, 255, 0), 2)
                cv2.putText(display, f"H{i+1}", (rx + 5, ry + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Draw ROI selection preview (while selecting)
        if roi_selecting and roi_drag_start is not None and roi_drag_end is not None:
            cv2.rectangle(display, roi_drag_start, roi_drag_end,
                          (0, 255, 255), 2)

        # Status bar
        if roi_selecting:
            cv2.putText(display, "ROI SELECT: RMB drag | ENTER add | ESC cancel",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            status = f"Holes: {len(rois)}" if rois else "No ROI (press S to add)"
            cv2.putText(display, status, (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for i, fit in enumerate(last_fits):
            if fit is not None and "error" not in fit:
                cv2.putText(display, f"H{i+1}: {fit['diameter_mm']:.3f} mm",
                            (10, 75 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0), 2)

        display = zoom_pan.apply_zoom_and_pan(display)
        cv2.imshow(win_name, display)

        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('s'):
            if not roi_selecting:
                roi_selecting = True
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print(f"\nROI selection mode ON (adding Hole {len(rois)+1}).")
                print("  RMB drag to draw ROI, ENTER to add, ESC to cancel.")
            else:
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print("ROI selection cancelled.")

        elif key == 13:  # ENTER - confirm and ADD ROI
            if roi_selecting and roi_drag_start and roi_drag_end:
                x1, y1 = roi_drag_start
                x2, y2 = roi_drag_end
                rx = max(0, min(x1, x2))
                ry = max(0, min(y1, y2))
                rw = abs(x2 - x1)
                rh = abs(y2 - y1)
                if rw > 5 and rh > 5:
                    rois.append((rx, ry, rw, rh))
                    last_fits = []
                    print(f"Hole {len(rois)} added: x={rx}, y={ry}, w={rw}, h={rh}")
                else:
                    print("ROI too small, draw again.")
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
            elif roi_selecting:
                print("Draw an ROI first (right-click drag).")

        elif key == 27:  # ESC - cancel ROI selection
            if roi_selecting:
                roi_selecting = False
                roi_drag_start = None
                roi_drag_end = None
                roi_dragging = False
                print("ROI selection cancelled.")

        elif key == ord('c'):
            rois.clear()
            last_fits.clear()
            print("All ROIs cleared.")

        elif key == ord('x'):
            try:
                import diagnostic_real_edge
                diagnostic_real_edge.run_diagnostics(frame, rois, measurer, args)
            except Exception as e:
                print(f"Diagnostics failed: {e}")

        elif key == ord('z'):
            if rois:
                removed = rois.pop()
                last_fits = []
                print(f"Removed last ROI. {len(rois)} remaining.")
            else:
                print("No ROIs to remove.")

        elif key == ord('m'):
            if not rois:
                print("[WARNING] No ROIs. Press S to add.")
                continue

            cv2.imwrite(f"./image_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png", frame)
            print(f"Image saved: ./image_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            last_fits = []
            for i, roi in enumerate(rois):
                if args.method == "compare":
                    fit_px = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method="pixel",
                    )
                    fit_sub = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method="subpixel",
                    )
                    
                    print(f"\n--- Hole {i+1} ---")
                    if "error" in fit_px or "error" in fit_sub:
                        print(f"FAILED (px={fit_px.get('error')}, sub={fit_sub.get('error')})")
                        last_fits.append({"error": "Failed in compare mode"})
                    else:
                        print(f"  Pixel D    : {fit_px['diameter_mm']:.4f} mm")
                        print(f"  Subpixel D : {fit_sub['diameter_mm']:.4f} mm")
                        delta = fit_sub['diameter_mm'] - fit_px['diameter_mm']
                        print(f"  Delta D    : {delta:+.4f} mm")
                        
                        fit_sub["method"] = "compare" # hack for drawing
                        last_fits.append(fit_sub)
                else:
                    fit = measurer.measure_hole(
                        frame, roi=roi,
                        gaussian_kernel=args.gaussian_kernel,
                        threshold_mode=args.threshold_mode,
                        threshold_value=args.threshold_value,
                        invert=args.invert,
                        min_area=args.min_area,
                        max_area=args.max_area if args.max_area > 0 else None,
                        min_circularity=args.min_circularity,
                        method=args.method,
                    )
                    last_fits.append(fit)
                    print(f"\n--- Hole {i+1} ---")
                    print_measurement(fit, args.reference_mm)

            if show_debug and last_fits:
                for fit in last_fits:
                    if "error" not in fit:
                        cv2.imshow("Debug: Binary", fit["debug_binary"])
                        break

        elif key == ord('r'):
            if not rois:
                print("[WARNING] No ROIs. Press S to add.")
                continue

            def get_frame():
                return True, frame.copy()

            run_repeated_measurement(
                measurer, get_frame, rois, args,
                reference_mm=args.reference_mm)

        elif key == ord('d'):
            show_debug = not show_debug
            print(f"Debug windows: {'ON' if show_debug else 'OFF'}")
            if not show_debug:
                cv2.destroyWindow("Debug: Grayscale")
                cv2.destroyWindow("Debug: Binary")

    cv2.destroyAllWindows()


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stage 2 - Pixel-Level Hole Measurement Baseline")

    # Input mode
    parser.add_argument("--image", type=str, default=None,
                        help="Path to static workpiece image. "
                             "If omitted, uses live camera.")
                             
    parser.add_argument("--pipeline", type=str, choices=["raw", "undistorted"],
                        default="raw", help="Calibration pipeline to use.")

    # Calibration
    parser.add_argument("--calibration", type=str,
                        default="",
                        help="Path to homography calibration JSON.")

    # Reference
    parser.add_argument("--reference_mm", type=float, default=None,
                        help="Reference diameter in mm from a reference "
                             "instrument (e.g. VMM, CMM).")

    # Repeated measurement
    parser.add_argument("--samples", type=int, default=30,
                        help="Number of samples for repeated measurement.")

    # Measurement Method
    parser.add_argument("--method", type=str, default="pixel",
                        choices=["pixel", "subpixel", "compare"],
                        help="Measurement method: pixel, subpixel, or compare")

    # Preprocessing
    parser.add_argument("--threshold_mode", type=str, default="otsu",
                        choices=["otsu", "binary"],
                        help="Thresholding mode.")
    parser.add_argument("--threshold_value", type=int, default=127,
                        help="Threshold value (binary mode only).")
    parser.add_argument("--invert", action="store_true",
                        help="Invert threshold (dark object on bright bg).")
    parser.add_argument("--gaussian_kernel", type=int, default=0,
                        help="Gaussian blur kernel size (0=disabled, must be odd >= 3).")

    # Contour filtering
    parser.add_argument("--min_area", type=float, default=500,
                        help="Minimum contour area in pixels.")
    parser.add_argument("--max_area", type=float, default=0,
                        help="Maximum contour area in pixels (0=unlimited).")
    parser.add_argument("--min_circularity", type=float, default=0.5,
                        help="Minimum circularity for hole candidate.")

    # Debug
    parser.add_argument("--debug", action="store_true",
                        help="Show debug windows (grayscale, binary).")

    args = parser.parse_args()

    print("=" * 50)
    print("STAGE 2/3 - HOLE MEASUREMENT SYSTEM")
    print("=" * 50)
    print()
    
    intrinsic = None
    if args.pipeline == "undistorted":
        from camera_intrinsic_calibration import IntrinsicCalibration
        intrinsic = IntrinsicCalibration()
        try:
            intrinsic.load_calibration()
        except Exception as e:
            print(f"[ERROR] Failed to load intrinsic calibration: {e}")
            exit(1)
        if not args.calibration:
            args.calibration = "homography_calibration_undistorted.json"
    else:
        if not args.calibration:
            args.calibration = "homography_calibration.json"

    print("Calibration:")
    if intrinsic is not None:
        print(f"  Intrinsic File      : camera_intrinsic_calibration.json")
    print(f"  Homography File     : {args.calibration}")

    H, cal_w, cal_h = load_homography(args.calibration)
    if H is not None:
        print(f"  Resolution          : {cal_w} x {cal_h}")
        print(f"  Homography          : loaded")
        if intrinsic is not None:
            if cal_w != intrinsic.image_size[0] or cal_h != intrinsic.image_size[1]:
                print(f"[ERROR] Intrinsic ({intrinsic.image_size[0]}x{intrinsic.image_size[1]}) and Homography ({cal_w}x{cal_h}) resolutions DO NOT MATCH!")
                exit(1)
    else:
        print("  Homography          : FAILED")
        exit(1)

    print()
    print("Settings:")
    print(f"  Measurement Pipeline: {args.pipeline.upper()}")
    print(f"  Edge Method         : {args.method}")
    print(f"  Threshold mode      : {args.threshold_mode}")
    print(f"  Threshold value     : {args.threshold_value}")
    print(f"  Invert              : {args.invert}")
    print(f"  Gaussian kernel     : {args.gaussian_kernel}")
    print(f"  Min area            : {args.min_area}")
    print(f"  Max area            : {args.max_area if args.max_area > 0 else 'unlimited'}")
    print(f"  Min circularity     : {args.min_circularity}")
    print(f"  Reference mm        : {args.reference_mm if args.reference_mm else 'N/A'}")
    print(f"  Samples (repeat)    : {args.samples}")
    print()

    if args.image:
        run_static(args, intrinsic)
    else:
        run_live(args, intrinsic)
