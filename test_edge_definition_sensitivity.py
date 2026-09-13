import cv2
import numpy as np
import json
import os
import datetime
import csv
import argparse
import matplotlib.pyplot as plt
from object_measurement import ObjectMeasurement
from planar_calibration import PlanarCalibration
from camera_intrinsic_calibration import IntrinsicCalibration
from utils import CameraUI
import tkinter as tk

def extract_otsu_crossing(gray, contour, otsu_val, search_radius=5, normal_sample_count=11):
    pts = contour.reshape(-1, 2).astype(np.float64)
    n = len(pts)

    if n < 5:
        return pts.astype(np.float32)

    h, w = gray.shape[:2]

    if normal_sample_count < 3:
        normal_sample_count = 3
    if normal_sample_count % 2 == 0:
        normal_sample_count += 1

    offsets = np.linspace(-search_radius, search_radius, normal_sample_count)
    subpixel_pts = []
    centroid = np.mean(pts, axis=0)

    for i in range(n):
        ip = (i + 1) % n
        im = (i - 1) % n
        tangent = pts[ip] - pts[im]
        tang_len = np.linalg.norm(tangent)
        if tang_len < 1e-6:
            continue

        normal = np.array([-tangent[1], tangent[0]]) / tang_len
        radial = pts[i] - centroid
        if np.dot(normal, radial) < 0:
            normal = -normal

        px, py = pts[i]
        sample_coords_x = px + offsets * normal[0]
        sample_coords_y = py + offsets * normal[1]

        if (np.any(sample_coords_x < 0) or
            np.any(sample_coords_x >= w - 1) or
            np.any(sample_coords_y < 0) or
            np.any(sample_coords_y >= h - 1)):
            continue

        profile = np.zeros(normal_sample_count, dtype=np.float64)
        for j in range(normal_sample_count):
            sx, sy = sample_coords_x[j], sample_coords_y[j]
            x0, y0 = int(sx), int(sy)
            fx, fy = sx - x0, sy - y0

            val = (gray[y0, x0] * (1 - fx) * (1 - fy) +
                   gray[y0, min(x0 + 1, w - 1)] * fx * (1 - fy) +
                   gray[min(y0 + 1, h - 1), x0] * (1 - fx) * fy +
                   gray[min(y0 + 1, h - 1), min(x0 + 1, w - 1)] * fx * fy)
            profile[j] = val

        # Find zero crossing of (profile - otsu_val)
        # Search from center outward or just find the crossing closest to center
        center_idx = normal_sample_count // 2
        diff = profile - otsu_val
        
        crossing_idx = -1
        delta = 0.0
        
        # Simple search for crossing nearest to center
        min_dist = float('inf')
        for j in range(normal_sample_count - 1):
            if diff[j] * diff[j+1] <= 0:
                dist = abs(j - center_idx)
                if dist < min_dist:
                    min_dist = dist
                    crossing_idx = j
                    # Linear interpolation
                    if abs(diff[j+1] - diff[j]) > 1e-6:
                        delta = diff[j] / (diff[j] - diff[j+1])
                    else:
                        delta = 0.0
                        
        if crossing_idx != -1:
            edge_offset_idx = crossing_idx + delta
            t = edge_offset_idx / (normal_sample_count - 1)
            edge_offset = offsets[0] + t * (offsets[-1] - offsets[0])
            
            sub_x = px + edge_offset * normal[0]
            sub_y = py + edge_offset * normal[1]
            subpixel_pts.append([sub_x, sub_y])

    if not subpixel_pts:
        return pts.astype(np.float32)
        
    return np.array(subpixel_pts, dtype=np.float32)

def generate_diagnostics_plot(roi_gray, all_results, ts, roi_offset):
    os.makedirs("diagnostics", exist_ok=True)
    plt.figure(figsize=(10, 10))
    plt.imshow(roi_gray, cmap='gray')
    plt.title("Edge Definition Sensitivity - Circle Fits Overlay")
    
    rx, ry = roi_offset
    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'orange', 'purple']
    
    for i, res in enumerate(all_results):
        if "error" in res:
            continue
            
        method = res["method"]
        cx = res["center_x_px"] - rx
        cy = res["center_y_px"] - ry
        r_px = res["radius_px"]
        
        circle = plt.Circle((cx, cy), r_px, color=colors[i % len(colors)], fill=False, label=f"{method} (D={res['diameter_mm']:.3f})")
        plt.gca().add_patch(circle)
        
    plt.legend()
    plt.axis('off')
    plot_path = f"diagnostics/edge_definition_sensitivity_{ts}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved overlay plot to {plot_path}")

def run_experiment(frame, roi, measurer, args):
    rx, ry, rw, rh = roi
    roi_bgr = frame[ry:ry+rh, rx:rx+rw]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    
    otsu_val, binary = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    
    contours, areas = measurer.extract_contours(binary)
    best_cnt, _ = measurer.select_best_hole_contour(contours, areas)
    
    if best_cnt is None:
        print("[ERROR] No valid hole contour found in ROI.")
        return
        
    all_results = []
    
    def process_pts(pts, method_name, threshold_val=None):
        # Shift back to full frame
        pts_full = pts + np.array([rx, ry], dtype=np.float32)
        pts_mm = measurer.transform_points_to_mm(pts_full)
        fit = measurer.fit_circle_least_squares(pts_mm)
        if fit is None:
            return {"method": method_name, "error": "Circle fit failed"}
            
        # Re-project center to px for drawing
        c_mm = np.array([[fit["center_x_mm"], fit["center_y_mm"]]], dtype=np.float64)
        c_px = measurer.transform_points_to_pixel(c_mm)[0]
        
        # Estimate radius in pixels (average distance from center to contour points)
        cx, cy = c_px[0], c_px[1]
        r_px = np.mean(np.linalg.norm(pts_full - c_px, axis=1))
        
        res = {
            "method": method_name,
            "diameter_mm": fit["diameter_mm"],
            "radius_mm": fit["radius_mm"],
            "center_x_mm": fit["center_x_mm"],
            "center_y_mm": fit["center_y_mm"],
            "radial_MAE_mm": fit["radial_mae_mm"],
            "radial_RMSE_mm": fit["radial_rmse_mm"],
            "number_of_boundary_points": fit["n_points"],
            "center_x_px": cx,
            "center_y_px": cy,
            "radius_px": r_px
        }
        if threshold_val is not None:
            res["threshold_value"] = threshold_val
            
        all_results.append(res)
        return res
        
    # 1. PIXEL_CONTOUR
    pts_pixel = best_cnt.reshape(-1, 2).astype(np.float32)
    res_pixel = process_pts(pts_pixel, "PIXEL_CONTOUR")
    
    # 2. OTSU_CROSSING
    pts_otsu = extract_otsu_crossing(roi_gray, best_cnt, otsu_val)
    res_otsu = process_pts(pts_otsu, "OTSU_CROSSING")
    
    # 3. GRADIENT_MAX
    pts_grad, _ = measurer.extract_boundary_subpixel(roi_gray, best_cnt)
    res_grad = process_pts(pts_grad, "GRADIENT_MAX")
    
    # 4. THRESHOLD_SWEEP
    sweep_offsets = [-20, -10, 0, 10, 20]
    for offset in sweep_offsets:
        t_val = max(0, min(255, int(otsu_val + offset)))
        _, b_sweep = cv2.threshold(roi_gray, t_val, 255, cv2.THRESH_BINARY)
        c_sweep, a_sweep = measurer.extract_contours(b_sweep)
        best_c_sweep, _ = measurer.select_best_hole_contour(c_sweep, a_sweep)
        if best_c_sweep is not None:
            p_sweep = best_c_sweep.reshape(-1, 2).astype(np.float32)
            process_pts(p_sweep, f"THRESHOLD_SWEEP_{offset:+d}", t_val)
            
    # Calculate delta vs Otsu
    otsu_sweep_res = next((r for r in all_results if r["method"] == "THRESHOLD_SWEEP_+0"), None)
    if otsu_sweep_res:
        ref_d = otsu_sweep_res["diameter_mm"]
        for r in all_results:
            if "THRESHOLD_SWEEP" in r["method"]:
                r["delta_diameter_vs_otsu_mm"] = r["diameter_mm"] - ref_d
                
    # Calculate Span
    valid_diams = [r["diameter_mm"] for r in all_results if "error" not in r]
    if valid_diams:
        span = max(valid_diams) - min(valid_diams)
    else:
        span = 0.0
        
    print("\n==================================================")
    print("EDGE DEFINITION SENSITIVITY DIAGNOSTIC")
    print("==================================================")
    if args.reference_mm:
        print(f"Reference Diameter : {args.reference_mm:.4f} mm")
    print(f"Otsu Threshold     : {otsu_val:.1f}")
    print(f"Total Span         : {span:.4f} mm")
    print("--------------------------------------------------")
    
    for r in all_results:
        if "error" in r:
            print(f"{r['method']:<25} : FAILED")
            continue
        print(f"{r['method']:<25} : D={r['diameter_mm']:.4f} mm | Pts={r['number_of_boundary_points']}")
        if "delta_diameter_vs_otsu_mm" in r:
            print(f"  Thresh={r['threshold_value']:<3} | Delta vs Otsu={r['delta_diameter_vs_otsu_mm']:+.4f} mm")
    print("==================================================\n")
    
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save CSV
    os.makedirs("results", exist_ok=True)
    csv_path = f"results/edge_definition_sensitivity_{ts}.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["method", "diameter_mm", "radius_mm", "center_x_mm", "center_y_mm", "radial_MAE_mm", "radial_RMSE_mm", "number_of_boundary_points", "threshold_value", "delta_diameter_vs_otsu_mm"]
        writer.writerow(header)
        for r in all_results:
            if "error" in r:
                continue
            writer.writerow([r.get(h, "") for h in header])
            
    print(f"Saved CSV to {csv_path}")
    
    # Save JSON
    json_path = f"results/edge_definition_sensitivity_{ts}.json"
    report = {
        "timestamp": ts,
        "otsu_threshold": otsu_val,
        "diameter_span_mm": span,
        "results": all_results
    }
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=4)
        
    print(f"Saved JSON to {json_path}")
    
    # Save Visualization
    generate_diagnostics_plot(roi_gray, all_results, ts, (rx, ry))

def run_interactive():
    parser = argparse.ArgumentParser(description="Edge Definition Sensitivity Diagnostic")
    parser.add_argument("--reference_mm", type=float, default=None, help="Reference diameter in mm")
    args = parser.parse_args()
    
    config = {}
    if os.path.exists("camera_config.json"):
        with open("camera_config.json", "r") as f:
            config = json.load(f)
            
    cam = cv2.VideoCapture(config.get("camera_id", 0), cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, config.get("resolution_w", 3840))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.get("resolution_h", 2160))
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if "focus" in config:
        cam.set(cv2.CAP_PROP_FOCUS, config["focus"])
        
    intrinsic = IntrinsicCalibration()
    try:
        intrinsic.load_calibration("camera_intrinsic_calibration.json")
    except Exception as e:
        print(f"[ERROR] Intrinsic calibration missing: {e}")
        return
        
    with open("homography_calibration_undistorted.json", "r") as f:
        H_data = json.load(f)
        H = np.array(H_data["H"], dtype=np.float64)
        
    measurer = ObjectMeasurement(H)
    ui = CameraUI(cam)
    
    cv2.namedWindow("Edge Sensitivity Diagnostic", cv2.WINDOW_NORMAL)
    
    roi_selecting = False
    roi_drag_start = None
    roi_drag_end = None
    roi_dragging = False
    roi = None
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal roi_selecting, roi_drag_start, roi_drag_end, roi_dragging, roi
        
        if event == cv2.EVENT_RBUTTONDOWN:
            roi_drag_start = (x, y)
            roi_drag_end = (x, y)
            roi_dragging = True
            roi_selecting = True
        elif event == cv2.EVENT_MOUSEMOVE and roi_dragging:
            roi_drag_end = (x, y)
        elif event == cv2.EVENT_RBUTTONUP and roi_dragging:
            roi_drag_end = (x, y)
            roi_dragging = False
            x1, y1 = roi_drag_start
            x2, y2 = roi_drag_end
            rx = max(0, min(x1, x2))
            ry = max(0, min(y1, y2))
            rw = abs(x2 - x1)
            rh = abs(y2 - y1)
            if rw > 10 and rh > 10:
                roi = (rx, ry, rw, rh)
                print(f"ROI selected: {roi}")
            roi_selecting = False

    cv2.setMouseCallback("Edge Sensitivity Diagnostic", mouse_callback)
    
    print("\n--- DIAGNOSTIC CONTROLS ---")
    print(" RMB Drag : Select ROI around the hole")
    print(" ENTER    : Run edge sensitivity analysis on selected ROI")
    print(" ESC      : Quit")
    
    while True:
        try:
            ui.update()
        except tk.TclError:
            break
            
        ret, frame = cam.read()
        if not ret:
            break
            
        try:
            frame = intrinsic.undistort_image(frame)
        except Exception:
            pass
            
        display = frame.copy()
        
        if roi_selecting and roi_drag_start and roi_drag_end:
            cv2.rectangle(display, roi_drag_start, roi_drag_end, (0, 255, 255), 2)
        elif roi:
            rx, ry, rw, rh = roi
            cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
            
        cv2.imshow("Edge Sensitivity Diagnostic", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 13: # ENTER
            if roi:
                print("Running diagnostic...")
                run_experiment(frame, roi, measurer, args)
                print("Done. You can select another ROI or press ESC to quit.")
            else:
                print("Please draw an ROI first using Right Mouse Button.")

    cam.release()
    cv2.destroyAllWindows()
    try:
        ui.destroy()
    except:
        pass

if __name__ == "__main__":
    run_interactive()
