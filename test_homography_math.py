import numpy as np
import cv2
from planar_calibration import PlanarCalibration

def test_homography_math():
    print("=== Testing Planar Calibration Mathematical Core ===")
    
    # 1. Use the actual PlanarCalibration class to get the exact true physical points
    square_size = 35.0
    cols, rows = 5, 7
    calibrator = PlanarCalibration(square_size_mm=square_size, pattern_size=(cols, rows))
    
    # Get ground truth 3D points
    all_obj_pts = calibrator.board.getChessboardCorners()
    obj_pts = all_obj_pts.reshape(-1, 3).astype(np.float32)
    num_pts = len(obj_pts)
    
    # 2. Create a known synthetic homography (simulating camera projection)
    # Camera intrinsic matrix (dummy)
    K = np.array([
        [1500, 0, 1920],
        [0, 1500, 1080],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Camera extrinsic (rotation and translation)
    # Look slightly down at the plane
    rvec = np.array([0.5, 0.2, 0.1], dtype=np.float32)
    tvec = np.array([-50, -50, 500], dtype=np.float32)
    
    R, _ = cv2.Rodrigues(rvec)
    
    # Homography from z=0 plane to image plane: H = K * [r1, r2, t]
    H_true = K @ np.column_stack((R[:, 0], R[:, 1], tvec))
    
    # Normalize H_true
    H_true /= H_true[2, 2]
    
    # Generate perfect image points
    img_pts_homogeneous = H_true @ np.column_stack((obj_pts[:, :2], np.ones(num_pts))).T
    img_pts = (img_pts_homogeneous[:2] / img_pts_homogeneous[2]).T.astype(np.float32)
    
    # Add minor floating point noise
    img_pts += np.random.normal(0, 1e-4, img_pts.shape).astype(np.float32)
    
    # 3. Use PlanarCalibration to recover mapping
    # Mocking charuco ids (0 to num_pts-1)
    charuco_ids = np.arange(num_pts, dtype=np.int32).reshape(-1, 1)
    
    print("\nFitting Homography...")
    H_est, _ = calibrator.calculate_homography(img_pts, charuco_ids)
    
    if H_est is None:
        print("[FAIL] Failed to calculate homography.")
        return
        
    print("[PASS] Homography calculated successfully.")
    
    # 4. Test pixel_to_mm and mm_to_pixel round trips
    print("\nTesting coordinate round trips...")
    
    max_error_mm = 0.0
    for i in range(num_pts):
        true_x_mm, true_y_mm = obj_pts[i, 0], obj_pts[i, 1]
        px, py = img_pts[i, 0], img_pts[i, 1]
        
        # Test pixel -> mm
        est_x_mm, est_y_mm = calibrator.pixel_to_mm(px, py)
        err = np.sqrt((true_x_mm - est_x_mm)**2 + (true_y_mm - est_y_mm)**2)
        if err > max_error_mm:
            max_error_mm = err
            
        # Test mm -> pixel
        est_px, est_py = calibrator.mm_to_pixel(est_x_mm, est_y_mm)
        px_err = np.sqrt((px - est_px)**2 + (py - est_py)**2)
        
        if px_err > 1e-3:
            print(f"[FAIL] mm_to_pixel error too high: {px_err:.6f} px")
            return
            
    print(f"Max Pixel->MM Error: {max_error_mm:.8f} mm")
    
    if max_error_mm < 1e-3:
        print("[PASS] Pixel to MM projection is accurate within tolerance.")
    else:
        print("[FAIL] Projection error exceeds tolerance.")
        
    # 5. Test Cross Validation Execution
    print("\nTesting Cross-Validation pipeline execution...")
    try:
        cv_metrics = calibrator.run_cross_validation(img_pts, charuco_ids)
        if cv_metrics["valid_folds"] > 0:
            print("[PASS] Cross-validation executed successfully.")
        else:
            print("[FAIL] Cross-validation yielded 0 valid folds.")
    except Exception as e:
        print(f"[FAIL] Cross-validation crashed: {e}")

def test_spatial_validation_math():
    print("\n=== Testing Spatial Validation Math ===")
    from test_spatial_calibration import calculate_pairwise_distances, get_local_scale
    
    calibrator = PlanarCalibration(square_size_mm=35.0, pattern_size=(5, 7))
    all_obj_pts = calibrator.board.getChessboardCorners()
    num_pts = len(all_obj_pts)
    charuco_ids = np.arange(num_pts, dtype=np.int32).reshape(-1, 1)
    
    # 1. Identity Homography Test
    H_id = np.eye(3, dtype=np.float32)
    # The image points are exactly the physical points
    img_pts_id = all_obj_pts[:, :2].copy()
    
    pairs_id = calculate_pairwise_distances(img_pts_id.reshape(-1,1,2), charuco_ids, calibrator.board, H_id)
    errors_id = [p['absolute_error'] for p in pairs_id if 'absolute_error' in p] or [abs(p['signed_error']) for p in pairs_id]
    max_err_id = max(errors_id) if errors_id else float('inf')
    
    if max_err_id < 1e-5:
        print("[PASS] Identity Homography yields 0 distance error.")
    else:
        print(f"[FAIL] Identity Homography error: {max_err_id}")
        
    # 2. Known Scale Homography (1 mm = 10 px)
    scale = 10.0
    H_scale = np.array([
        [1/scale, 0, 0],
        [0, 1/scale, 0],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Image points are 10x physical points
    img_pts_scaled = (all_obj_pts[:, :2] * scale).astype(np.float32)
    
    pairs_scale = calculate_pairwise_distances(img_pts_scaled.reshape(-1,1,2), charuco_ids, calibrator.board, H_scale)
    errors_scale = [abs(p['signed_error']) for p in pairs_scale]
    max_err_scale = max(errors_scale) if errors_scale else float('inf')
    
    if max_err_scale < 1e-5:
        print("[PASS] Known Scale Homography yields 0 distance error.")
    else:
        print(f"[FAIL] Known Scale error: {max_err_scale}")
        
    # 3. Intentionally Biased Homography
    # We introduce a 5% scale error in X
    H_bias = np.array([
        [(1/scale) * 1.05, 0, 0],
        [0, 1/scale, 0],
        [0, 0, 1]
    ], dtype=np.float32)
    
    pairs_bias = calculate_pairwise_distances(img_pts_scaled.reshape(-1,1,2), charuco_ids, calibrator.board, H_bias)
    x_errors = [p['signed_error'] for p in pairs_bias if p['type'] == 'X']
    y_errors = [p['signed_error'] for p in pairs_bias if p['type'] == 'Y']
    
    # Expected X distance = 35.0 mm * 1.05 = 36.75 mm -> Error = +1.75 mm
    mean_x_err = np.mean(x_errors)
    mean_y_err = np.mean(y_errors)
    
    if abs(mean_x_err - 1.75) < 1e-4 and abs(mean_y_err) < 1e-4:
        print(f"[PASS] Biased Homography accurately exposes known spatial bias (X err: {mean_x_err:.4f}, Y err: {mean_y_err:.4f})")
    else:
        print(f"[FAIL] Biased Homography missed expected error. X:{mean_x_err} Y:{mean_y_err}")
        
    # 4. Local Resolution Diagnostic
    sx, sy = get_local_scale(H_scale, 100, 100)
    if abs(sx - 0.1) < 1e-5 and abs(sy - 0.1) < 1e-5:
        print(f"[PASS] Local resolution diagnostic correct ({sx:.4f} mm/px)")
    else:
        print(f"[FAIL] Local resolution diagnostic incorrect: {sx}, {sy}")

if __name__ == "__main__":
    test_homography_math()
    test_spatial_validation_math()
