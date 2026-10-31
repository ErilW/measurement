import cv2
import numpy as np
import json
import os
import datetime
from planar_calibration import PlanarCalibration
import matplotlib.pyplot as plt
import argparse

def get_local_scale(H, u, v):
    p0 = cv2.perspectiveTransform(np.array([[[float(u), float(v)]]]), H)[0][0]
    px = cv2.perspectiveTransform(np.array([[[float(u+1), float(v)]]]), H)[0][0]
    py = cv2.perspectiveTransform(np.array([[[float(u), float(v+1)]]]), H)[0][0]
    return np.linalg.norm(px - p0), np.linalg.norm(py - p0)

def calculate_pairwise_distances(charuco_corners, charuco_ids, board, H):
    """
    Computes pairwise physical distances between adjacent detected Charuco corners.
    Returns list of dicts with:
      u1,v1, u2,v2 (pixels)
      X1,Y1, X2,Y2 (measured mm)
      true_dist_mm, meas_dist_mm, signed_err, type ("X", "Y")
    """
    results = []
    if charuco_corners is None or len(charuco_corners) < 2:
        return results
        
    # Create map from corner ID to image point
    img_pts_map = {cid[0]: pt[0] for cid, pt in zip(charuco_ids, charuco_corners)}
    
    # Board dimensions (number of corners = pattern_size - 1)
    cols = board.getChessboardSize()[0] - 1
    rows = board.getChessboardSize()[1] - 1
    sq_size = board.getSquareLength()
    
    # Transform all points at once
    cids_sorted = sorted(img_pts_map.keys())
    img_pts_list = np.array([img_pts_map[cid] for cid in cids_sorted], dtype=np.float32)
    
    transformed_pts = cv2.perspectiveTransform(img_pts_list.reshape(-1, 1, 2), H).reshape(-1, 2)
    transformed_map = {cid: pt for cid, pt in zip(cids_sorted, transformed_pts)}
    
    for cid in cids_sorted:
        c_col = cid % cols
        c_row = cid // cols
        
        # Check Right neighbor (X direction)
        if c_col < cols - 1:
            right_id = cid + 1
            if right_id in transformed_map:
                p1_img = img_pts_map[cid]
                p2_img = img_pts_map[right_id]
                p1_mm = transformed_map[cid]
                p2_mm = transformed_map[right_id]
                
                meas_dist = np.linalg.norm(p1_mm - p2_mm)
                true_dist = sq_size
                
                results.append({
                    "u1": float(p1_img[0]), "v1": float(p1_img[1]),
                    "u2": float(p2_img[0]), "v2": float(p2_img[1]),
                    "mid_u": float((p1_img[0]+p2_img[0])/2),
                    "mid_v": float((p1_img[1]+p2_img[1])/2),
                    "X1": float(p1_mm[0]), "Y1": float(p1_mm[1]),
                    "X2": float(p2_mm[0]), "Y2": float(p2_mm[1]),
                    "true_dist": float(true_dist),
                    "meas_dist": float(meas_dist),
                    "signed_error": float(meas_dist - true_dist),
                    "type": "X"
                })
                
        # Check Bottom neighbor (Y direction)
        if c_row < rows - 1:
            bottom_id = cid + cols
            if bottom_id in transformed_map:
                p1_img = img_pts_map[cid]
                p2_img = img_pts_map[bottom_id]
                p1_mm = transformed_map[cid]
                p2_mm = transformed_map[bottom_id]
                
                meas_dist = np.linalg.norm(p1_mm - p2_mm)
                true_dist = sq_size
                
                results.append({
                    "u1": float(p1_img[0]), "v1": float(p1_img[1]),
                    "u2": float(p2_img[0]), "v2": float(p2_img[1]),
                    "mid_u": float((p1_img[0]+p2_img[0])/2),
                    "mid_v": float((p1_img[1]+p2_img[1])/2),
                    "X1": float(p1_mm[0]), "Y1": float(p1_mm[1]),
                    "X2": float(p2_mm[0]), "Y2": float(p2_mm[1]),
                    "true_dist": float(true_dist),
                    "meas_dist": float(meas_dist),
                    "signed_error": float(meas_dist - true_dist),
                    "type": "Y"
                })
                
    return results


def run_validation(args):
    cal_file = args.calibration
    if not cal_file:
        cal_file = "homography_calibration.json" if args.pipeline == "raw" else "homography_calibration_undistorted.json"
        
    calibrator = PlanarCalibration()
    calibrator.load_calibration(cal_file)
    
    if calibrator.H is None:
        print(f"[ERROR] Failed to load homography matrix from {cal_file}.")
        return
        
    print(f"Homography successfully loaded from {cal_file}")
    
    intrinsic = None
    if args.pipeline == "undistorted":
        from camera_intrinsic_calibration import IntrinsicCalibration
        intrinsic = IntrinsicCalibration()
        intrinsic.load_calibration()
        print("Loaded camera intrinsics.")
    
    if args.image:
        print(f"Running static validation on {args.image}")
        frame = cv2.imread(args.image)
        if frame is None:
            print("[ERROR] Could not read image.")
            return
        run_interactive_loop(calibrator, None, [frame], args)
    else:
        print("Running live camera validation.")
        import json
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
            
        run_interactive_loop(calibrator, cam, None, args, intrinsic)


def run_interactive_loop(calibrator, cam, static_frames, args, intrinsic=None):
    cv2.namedWindow("Spatial Validation", cv2.WINDOW_NORMAL)
    
    validation_records = []
    
    region_map = {
        ord('c'): "CENTER",
        ord('1'): "TOP_LEFT",
        ord('2'): "TOP_RIGHT",
        ord('3'): "BOTTOM_LEFT",
        ord('4'): "BOTTOM_RIGHT",
        ord('s'): "HOLE_SMALL_AREA",
        ord('l'): "HOLE_LARGE_AREA",
        ord('u'): "CUSTOM"
    }
    
    print("\n--- VALIDATION CONTROLS ---")
    print(" Place the ChArUco board in the target region and press:")
    for k, v in region_map.items():
        print(f"   {chr(k).upper()} - Capture region: {v}")
    print("   ESC - Finish and generate report")
    print("---------------------------\n")

    while True:
        if cam is not None:
            ret, frame = cam.read()
            if not ret:
                break
        else:
            frame = static_frames[0].copy()
            
        if intrinsic is not None:
            try:
                frame = intrinsic.undistort_image(frame)
            except Exception as e:
                print(f"[ERROR] Undistortion failed: {e}")
                break
                
        display = frame.copy()
        
        corners, ids = calibrator.detect_pattern(frame)
        if corners is not None:
            cv2.aruco.drawDetectedCornersCharuco(display, corners, ids, (0, 255, 0))
            
        cv2.putText(display, f"Validated Regions: {len(set(r['region'] for r in validation_records))}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(display, f"Total Pairwise Samples: {len(validation_records)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
        cv2.imshow("Spatial Validation", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27: # ESC
            break
            
        if key in region_map:
            region_name = region_map[key]
            cv2.imwrite(f"./spatial_{region_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png", frame)
            if corners is not None and len(corners) > 1:
                pairs = calculate_pairwise_distances(corners, ids, calibrator.board, calibrator.H)
                ts = datetime.datetime.now().isoformat()
                
                # Calculate resolution at centroid
                mid_u = np.mean([p[0][0] for p in corners])
                mid_v = np.mean([p[0][1] for p in corners])
                scale_x, scale_y = get_local_scale(calibrator.H, mid_u, mid_v)
                
                for p in pairs:
                    p["region"] = region_name
                    p["timestamp"] = ts
                    p["local_mm_per_px_x"] = scale_x
                    p["local_mm_per_px_y"] = scale_y
                    validation_records.append(p)
                    
                print(f"Captured {len(pairs)} pairwise samples in region: {region_name}")
            else:
                print(f"Cannot capture {region_name}: Board not adequately detected.")
                
    if cam is not None:
        cam.release()
    cv2.destroyAllWindows()
    
    if validation_records:
        generate_report(validation_records, calibrator, args.pipeline)
    else:
        print("No validation records collected. Exiting.")


def generate_report(records, calibrator, pipeline="raw"):
    os.makedirs("results", exist_ok=True)
    os.makedirs("diagnostics", exist_ok=True)
    
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"results/spatial_calibration_validation_{pipeline}_{ts}.csv"
    
    import csv
    keys = ["timestamp", "region", "type", "u1", "v1", "u2", "v2", "mid_u", "mid_v", 
            "X1", "Y1", "X2", "Y2", "true_dist", "meas_dist", "signed_error", "absolute_error",
            "relative_error_percent", "local_mm_per_px_x", "local_mm_per_px_y"]
            
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in records:
            # add derived keys
            r["absolute_error"] = abs(r["signed_error"])
            r["relative_error_percent"] = 100.0 * r["signed_error"] / r["true_dist"]
            # Write only desired keys
            writer.writerow({k: r[k] for k in keys})
            
    print(f"\nSaved raw validation measurements to {csv_path}")
    
    # Global stats
    all_errs = np.array([r["signed_error"] for r in records])
    all_abs = np.abs(all_errs)
    
    print("\n==================================================")
    print("SPATIAL CALIBRATION VALIDATION SUMMARY")
    print("==================================================")
    
    print("\nPER REGION STATISTICS:")
    print(f"{'Region':<20} {'Samples':<8} {'Mean Err':<10} {'MAE':<8} {'RMSE':<8} {'Max Abs':<8}")
    
    regions = set(r["region"] for r in records)
    region_stats = {}
    
    for reg in regions:
        reg_errs = np.array([r["signed_error"] for r in records if r["region"] == reg])
        reg_abs = np.abs(reg_errs)
        
        region_stats[reg] = {
            "samples": len(reg_errs),
            "mean_signed_error": float(np.mean(reg_errs)),
            "mae": float(np.mean(reg_abs)),
            "rmse": float(np.sqrt(np.mean(reg_errs**2))),
            "max_abs_error": float(np.max(reg_abs))
        }
        print(f"{reg:<20} {len(reg_errs):<8} {np.mean(reg_errs):+.4f}   {np.mean(reg_abs):.4f}   {np.sqrt(np.mean(reg_errs**2)):.4f}   {np.max(reg_abs):.4f}")
        
    print("\nGLOBAL STATISTICS:")
    print(f"Total pairwise references : {len(records)}")
    print(f"Mean signed error         : {np.mean(all_errs):+.4f} mm")
    print(f"MAE                       : {np.mean(all_abs):.4f} mm")
    print(f"RMSE                      : {np.sqrt(np.mean(all_errs**2)):.4f} mm")
    print(f"Max absolute error        : {np.max(all_abs):.4f} mm")
    
    # Save JSON report
    report = {
        "pipeline": pipeline,
        "validation_timestamp": ts,
        "source_csv": csv_path,
        "calibration_file_used": getattr(calibrator, 'loaded_file', 'unknown'),
        "H_matrix": calibrator.H.tolist(),
        "camera_resolution": [calibrator.image_width, calibrator.image_height],
        "number_of_regions": len(regions),
        "global_statistics": {
            "total_references": len(records),
            "mean_signed_error_mm": float(np.mean(all_errs)),
            "mae_mm": float(np.mean(all_abs)),
            "rmse_mm": float(np.sqrt(np.mean(all_errs**2))),
            "max_abs_error_mm": float(np.max(all_abs))
        },
        "per_region_statistics": region_stats
    }
    
    json_path = f"results/spatial_calibration_report_{pipeline}_{ts}.json"
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=4)
        
    # Spatial Error Map
    plt.figure(figsize=(10, 6))
    
    u = [r["mid_u"] for r in records]
    v = [r["mid_v"] for r in records]
    errs = [r["absolute_error"] for r in records]
    
    sc = plt.scatter(u, v, c=errs, cmap='viridis', s=100, alpha=0.7)
    plt.colorbar(sc, label="Absolute Error (mm)")
    
    if calibrator.image_width:
        plt.xlim(0, calibrator.image_width)
        plt.ylim(calibrator.image_height, 0)
    
    plt.title("Spatial Calibration Error Map (MAE)")
    plt.xlabel("Image U (px)")
    plt.ylabel("Image V (px)")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    map_path = f"diagnostics/spatial_calibration_error_map_{pipeline}.png"
    plt.savefig(map_path)
    plt.close()
    print(f"\nSpatial error map saved to {map_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1 Spatial Validation")
    parser.add_argument("--calibration", type=str, default="", help="Optional specific homography file")
    parser.add_argument("--image", type=str, default="", help="Optional static image for validation")
    parser.add_argument("--pipeline", type=str, choices=["raw", "undistorted"], default="raw", help="Which pipeline to validate")
    args = parser.parse_args()
    run_validation(args)
