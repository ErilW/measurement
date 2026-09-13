import numpy as np
import cv2
import os
from camera_intrinsic_calibration import IntrinsicCalibration

def test_zero_distortion():
    print("--- Test Zero Distortion ---")
    intrinsic = IntrinsicCalibration()
    intrinsic.image_size = (1920, 1080)
    intrinsic.camera_matrix = np.array([
        [1500, 0, 960],
        [0, 1500, 540],
        [0, 0, 1]
    ], dtype=np.float64)
    intrinsic.dist_coeffs = np.zeros(5, dtype=np.float64)
    
    # Generate random points
    pts = np.random.rand(10, 2) * [1920, 1080]
    
    undistorted = intrinsic.undistort_points(pts)
    error = np.max(np.linalg.norm(pts - undistorted, axis=1))
    
    if error < 1e-4:
        print("[PASS] Zero distortion produces identical points.")
    else:
        print(f"[FAIL] Zero distortion error: {error}")

def test_known_distortion():
    print("\n--- Test Known Distortion (Numerical Recovery) ---")
    intrinsic = IntrinsicCalibration()
    w, h = 1920, 1080
    intrinsic.image_size = (w, h)
    
    # 1. Setup Camera Matrix
    cx, cy = w / 2, h / 2
    fx, fy = 1500.0, 1500.0
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)
    
    # 2. Setup Non-Zero Distortion Coefficients
    # (k1, k2, p1, p2, k3)
    dist = np.array([0.1, -0.05, 0.001, -0.002, 0.01], dtype=np.float64)
    
    intrinsic.camera_matrix = K
    intrinsic.dist_coeffs = dist
    
    # 3. Define ideal analytical points (normalized image coordinates)
    # We will pick corner, center, top, bottom, left, right regions.
    ideal_pts = np.array([
        [cx, cy],                   # center
        [cx - 500, cy],             # left
        [cx + 500, cy],             # right
        [cx, cy - 400],             # top
        [cx, cy + 400],             # bottom
        [100, 100],                 # top-left
        [w - 100, 100],             # top-right
        [100, h - 100],             # bottom-left
        [w - 100, h - 100],         # bottom-right
    ], dtype=np.float64)
    
    # We need to compute what these points would look like if they were DISTORTED by the camera.
    # cv2.projectPoints applies the distortion model to 3D object points to yield 2D distorted pixels.
    # So we convert our ideal 2D pixels to 3D rays at Z=1.
    obj_pts = np.zeros((len(ideal_pts), 3), dtype=np.float64)
    obj_pts[:, 0] = (ideal_pts[:, 0] - cx) / fx
    obj_pts[:, 1] = (ideal_pts[:, 1] - cy) / fy
    obj_pts[:, 2] = 1.0
    
    rvec = np.zeros(3, dtype=np.float64)
    tvec = np.zeros(3, dtype=np.float64)
    
    distorted_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    distorted_pts = distorted_pts.reshape(-1, 2)
    
    # 4. Use the pipeline to undistort
    recovered_pts = intrinsic.undistort_points(distorted_pts)
    
    # 5. Evaluate recovery error
    errors = np.linalg.norm(recovered_pts - ideal_pts, axis=1)
    
    max_error = np.max(errors)
    mean_error = np.mean(errors)
    
    print(f"Tested {len(ideal_pts)} points across FOV.")
    print(f"Max Recovery Error  : {max_error:.6f} px")
    print(f"Mean Recovery Error : {mean_error:.6f} px")
    
    if max_error < 1e-3:
        print("[PASS] True numerical recovery test passed. Undistortion accurately inverts known OpenCV distortion.")
    else:
        print("[FAIL] Undistortion failed to recover ideal points.")

def test_resolution_safety():
    print("\n--- Test Resolution Safety ---")
    intrinsic = IntrinsicCalibration()
    intrinsic.image_size = (3840, 2160)
    intrinsic.camera_matrix = np.eye(3)
    intrinsic.dist_coeffs = np.zeros(5)
    
    dummy_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    try:
        intrinsic.undistort_image(dummy_img)
        print("[FAIL] Failed to catch resolution mismatch.")
    except ValueError as e:
        if "Resolution mismatch" in str(e):
            print("[PASS] Caught resolution mismatch successfully.")
        else:
            print(f"[FAIL] Caught wrong error: {e}")

def test_missing_file():
    print("\n--- Test Missing File ---")
    intrinsic = IntrinsicCalibration()
    try:
        intrinsic.load_calibration("does_not_exist.json")
        print("[FAIL] Did not catch missing file.")
    except FileNotFoundError:
        print("[PASS] Caught missing file successfully.")

if __name__ == "__main__":
    print("=== INTRINSIC MATH TESTS ===")
    test_zero_distortion()
    test_known_distortion()
    test_resolution_safety()
    test_missing_file()
