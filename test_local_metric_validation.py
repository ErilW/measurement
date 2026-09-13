import cv2
import numpy as np
import json
import os
import datetime
import csv
import argparse
from planar_calibration import PlanarCalibration
from camera_intrinsic_calibration import IntrinsicCalibration
from utils import CameraUI
import tkinter as tk
import math

def get_local_scale(H, u, v):
    p0 = cv2.perspectiveTransform(np.array([[[float(u), float(v)]]]), H)[0][0]
    px = cv2.perspectiveTransform(np.array([[[float(u+1), float(v)]]]), H)[0][0]
    py = cv2.perspectiveTransform(np.array([[[float(u), float(v+1)]]]), H)[0][0]
    return np.linalg.norm(px - p0), np.linalg.norm(py - p0)

def calculate_pairwise_distances(charuco_corners, charuco_ids, board, H, target_x, target_y, radius):
    accepted = []
    rejected = []
    
    if charuco_corners is None or len(charuco_corners) < 2:
        return accepted, rejected
        
    img_pts_map = {cid[0]: pt[0] for cid, pt in zip(charuco_ids, charuco_corners)}
    
    cols = board.getChessboardSize()[0] - 1
    rows = board.getChessboardSize()[1] - 1
    sq_size = board.getSquareLength()
    
    cids_sorted = sorted(img_pts_map.keys())
    img_pts_list = np.array([img_pts_map[cid] for cid in cids_sorted], dtype=np.float32)
    
    transformed_pts = cv2.perspectiveTransform(img_pts_list.reshape(-1, 1, 2), H).reshape(-1, 2)
    transformed_map = {cid: pt for cid, pt in zip(cids_sorted, transformed_pts)}
    
    def process_pair(id1, id2, p_type):
        p1_img = img_pts_map[id1]
        p2_img = img_pts_map[id2]
        p1_mm = transformed_map[id1]
        p2_mm = transformed_map[id2]
        
        meas_dist = np.linalg.norm(p1_mm - p2_mm)
        true_dist = sq_size
        
        mid_u = float((p1_img[0]+p2_img[0])/2)
        mid_v = float((p1_img[1]+p2_img[1])/2)
        
        dist_to_target = math.sqrt((mid_u - target_x)**2 + (mid_v - target_y)**2)
        
        record = {
            "u1": float(p1_img[0]), "v1": float(p1_img[1]),
            "u2": float(p2_img[0]), "v2": float(p2_img[1]),
            "mid_u": mid_u, "mid_v": mid_v,
            "X1": float(p1_mm[0]), "Y1": float(p1_mm[1]),
            "X2": float(p2_mm[0]), "Y2": float(p2_mm[1]),
            "true_dist": float(true_dist),
            "meas_dist": float(meas_dist),
            "signed_error": float(meas_dist - true_dist),
            "type": p_type,
            "dist_to_target": dist_to_target
        }
        
        if dist_to_target <= radius:
            accepted.append(record)
        else:
            rejected.append(record)
            
    for cid in cids_sorted:
        c_col = cid % cols
        c_row = cid // cols
        
        if c_col < cols - 1:
            right_id = cid + 1
            if right_id in transformed_map:
                process_pair(cid, right_id, "X")
                
        if c_row < rows - 1:
            bottom_id = cid + cols
            if bottom_id in transformed_map:
                process_pair(cid, bottom_id, "Y")
                
    return accepted, rejected

def report_stats(name, records):
    if not records:
        return
    errs = np.array([r["signed_error"] for r in records])
    abs_errs = np.abs(errs)
    print(f"--- {name} ---")
    print(f"  Samples         : {len(records)}")
    print(f"  Mean Signed Err : {np.mean(errs):+.4f} mm")
    print(f"  MAE             : {np.mean(abs_errs):.4f} mm")
    print(f"  RMSE            : {np.sqrt(np.mean(errs**2)):.4f} mm")
    print(f"  Max Abs Err     : {np.max(abs_errs):.4f} mm")

def generate_report(records, calibrator):
    os.makedirs("results", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"results/local_metric_validation_{ts}.csv"
    
    keys = ["timestamp", "region", "type", "u1", "v1", "u2", "v2", "mid_u", "mid_v", 
            "X1", "Y1", "X2", "Y2", "true_dist", "meas_dist", "signed_error", "absolute_error",
            "relative_error_percent", "local_mm_per_px_x", "local_mm_per_px_y", "dist_to_target"]
            
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in records:
            r["absolute_error"] = abs(r["signed_error"])
            r["relative_error_percent"] = 100.0 * r["signed_error"] / r["true_dist"]
            writer.writerow({k: r[k] for k in keys})
            
    print(f"\nSaved raw validation measurements to {csv_path}")
    
    print("\n==================================================")
    print("LOCAL METRIC VALIDATION SUMMARY (UNDISTORTED)")
    print("==================================================")
    
    x_pairs = [r for r in records if r["type"] == "X"]
    y_pairs = [r for r in records if r["type"] == "Y"]
    
    report_stats("X-Oriented Pairs", x_pairs)
    report_stats("Y-Oriented Pairs", y_pairs)
    report_stats("Combined Local Metrics", records)
    
    # Save JSON report
    report = {
        "pipeline": "undistorted",
        "validation_timestamp": ts,
        "source_csv": csv_path,
        "calibration_file_used": getattr(calibrator, 'loaded_file', 'unknown'),
        "H_matrix": calibrator.H.tolist(),
        "camera_resolution": [calibrator.image_size[0], calibrator.image_size[1]] if hasattr(calibrator, 'image_size') else None,
        "per_region_statistics": {} # Legacy compatibility if needed
    }
    
    json_path = f"results/local_metric_report_{ts}.json"
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=4)
        
    print(f"JSON report saved to {json_path}")

def run_interactive_loop(args):
    print("Initializing UNDISTORTED local metric validation pipeline...")
    
    target_x = 2300
    target_y = 950
    target_radius = args.target_radius_px
    
    # 1. Load Camera Config
    config = {}
    if os.path.exists("camera_config.json"):
        with open("camera_config.json", "r") as f:
            config = json.load(f)
            
    # 2. Start Camera
    cam = cv2.VideoCapture(config.get("camera_id", 0), cv2.CAP_DSHOW)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, config.get("resolution_w", 3840))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.get("resolution_h", 2160))
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if "focus" in config:
        cam.set(cv2.CAP_PROP_FOCUS, config["focus"])
        
    # 3. Load Intrinsic Calibration
    intrinsic = IntrinsicCalibration()
    try:
        intrinsic.load_calibration("camera_intrinsic_calibration.json")
        print("Loaded camera_intrinsic_calibration.json")
    except Exception as e:
        print(f"[ERROR] Failed to load intrinsic calibration: {e}")
        return
        
    # 4. Load Undistorted Homography
    cal_file = "homography_calibration_undistorted.json"
    calibrator = PlanarCalibration()
    calibrator.load_calibration(cal_file)
    if calibrator.H is None:
        print(f"[ERROR] Failed to load homography matrix from {cal_file}")
        return
    print(f"Loaded {cal_file}")
    
    # 5. Initialize Camera UI for adjusting settings
    ui = CameraUI(cam)
    
    cv2.namedWindow("Local Metric Validation", cv2.WINDOW_NORMAL)
    
    validation_records = []
    
    region_map = {
        ord('m'): "MEASUREMENT_AREA"
    }
    
    print("\n--- VALIDATION CONTROLS ---")
    print(f" TARGET: x={target_x}, y={target_y}, radius={target_radius} px")
    print(" Place the ChArUco board exactly in the target region and press:")
    for k, v in region_map.items():
        print(f"   {chr(k).upper()} - Capture region: {v}")
    print("   ESC - Finish and generate report")
    print("---------------------------\n")

    while True:
        try:
            ui.update()
        except tk.TclError:
            break
            
        ret, frame = cam.read()
        if not ret:
            print("[ERROR] Camera grab failed.")
            break
            
        try:
            frame = intrinsic.undistort_image(frame)
        except Exception as e:
            print(f"[ERROR] Undistortion failed: {e}")
            break
                
        display = frame.copy()
        
        # --- Draw Target Guide for the User ---
        cv2.drawMarker(display, (target_x, target_y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.circle(display, (target_x, target_y), int(target_radius), (0, 0, 255), 2)
        cv2.putText(display, "TARGET MEASUREMENT AREA", (target_x - 150, target_y - int(target_radius) - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        # --------------------------------------
        
        corners, ids = calibrator.detect_pattern(frame)
        
        accepted = []
        rejected = []
        if corners is not None and len(corners) > 1:
            accepted, rejected = calculate_pairwise_distances(corners, ids, calibrator.board, calibrator.H, target_x, target_y, target_radius)
            
            # Draw accepted
            for p in accepted:
                cv2.circle(display, (int(p["mid_u"]), int(p["mid_v"])), 4, (0, 255, 0), -1)
            # Draw rejected
            for p in rejected:
                cv2.circle(display, (int(p["mid_u"]), int(p["mid_v"])), 4, (128, 128, 128), -1)
                
            cv2.putText(display, f"Local Pairs: {len(accepted)}", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(display, f"Distant Pairs: {len(rejected)}", (10, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
            
        cv2.putText(display, f"Validated Regions: {len(set(r['region'] for r in validation_records))}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(display, f"Total Pairwise Samples: {len(validation_records)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
        cv2.imshow("Local Metric Validation", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27: # ESC
            break
            
        if key in region_map:
            region_name = region_map[key]
            if corners is None or len(corners) < 2:
                print(f"[WARNING] Not enough ChArUco corners detected for {region_name}.")
                continue
                
            accepted_pairs, rejected_pairs = calculate_pairwise_distances(corners, ids, calibrator.board, calibrator.H, target_x, target_y, target_radius)
            
            print(f"\n[Captured {region_name}]")
            print(f"Detected adjacent pairs : {len(accepted_pairs) + len(rejected_pairs)}")
            print(f"Accepted local pairs    : {len(accepted_pairs)}")
            print(f"Rejected distant pairs  : {len(rejected_pairs)}")
            
            if not accepted_pairs:
                print(f"[WARNING] No local pairs found within radius {target_radius} px.")
                continue
                
            ts = datetime.datetime.now().isoformat()
            local_scales = []
            
            for d in accepted_pairs:
                d["timestamp"] = ts
                d["region"] = region_name
                
                # Compute local mm/px scaling
                sx, sy = get_local_scale(calibrator.H, d["mid_u"], d["mid_v"])
                d["local_mm_per_px_x"] = float(sx)
                d["local_mm_per_px_y"] = float(sy)
                local_scales.append((sx, sy))
                
                validation_records.append(d)
                print(f"  {d['type']}-pair | True={d['true_dist']:.3f} mm | Meas={d['meas_dist']:.3f} mm | Err={d['signed_error']:+.3f} mm | Mid=({d['mid_u']:.1f}, {d['mid_v']:.1f}) | Dist={d['dist_to_target']:.1f} px")
                
            if local_scales:
                mean_sx = np.mean([s[0] for s in local_scales])
                mean_sy = np.mean([s[1] for s in local_scales])
                print(f"  -> Local Scale X: {mean_sx:.6f} mm/px")
                print(f"  -> Local Scale Y: {mean_sy:.6f} mm/px")

    cam.release()
    cv2.destroyAllWindows()
    try:
        ui.destroy()
    except:
        pass
    
    if validation_records:
        generate_report(validation_records, calibrator)
    else:
        print("No validation records collected. Exiting.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Metric Validation")
    parser.add_argument("--target_radius_px", type=float, default=350, help="Radius around target coordinate to accept pairs (px)")
    args = parser.parse_args()
    
    run_interactive_loop(args)
