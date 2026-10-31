import cv2
import argparse
import os
import json
import matplotlib.pyplot as plt
import numpy as np
from camera_intrinsic_calibration import IntrinsicCalibration
from utils import CameraUI
from datetime import datetime

def run_intrinsic_calibration(square_size, marker_size, cols, rows):
    print("=== LIVE INTRINSIC CAMERA CALIBRATION ===")
    print("Capturing diverse views of the ChArUco board.")
    print("Controls:")
    print("  SPACE - Capture frame")
    print("  R     - Remove last capture")
    print("  C     - Calibrate and Save")
    print("  Q/ESC - Quit without saving")
    
    config = {}
    if os.path.exists("camera_config.json"):
        with open("camera_config.json", "r") as f:
            config = json.load(f)
            
    cam = cv2.VideoCapture(config.get("camera_id", 0), cv2.CAP_MSMF)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, config.get("resolution_w", 3840))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, config.get("resolution_h", 2160))
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    if "focus" in config:
        cam.set(cv2.CAP_PROP_FOCUS, config["focus"])
        
    actual_w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera Resolution: {actual_w} x {actual_h}")
    
    ui = CameraUI(cam)
    
    calibrator = IntrinsicCalibration(square_size, marker_size, (cols, rows))
    
    cv2.namedWindow("Intrinsic Calibration", cv2.WINDOW_NORMAL)
    
    while True:
        try:
            ui.update()
        except:
            break
            
        ret, frame = cam.read()
        if not ret:
            break
            
        display = frame.copy()
        
        success, corners, ids = calibrator.add_frame(frame)
        if success:
            cv2.aruco.drawDetectedCornersCharuco(display, corners, ids, (0, 255, 0))
            
            is_diverse, reason = calibrator.check_diversity(corners, ids)
            if not is_diverse:
                cv2.putText(display, f"WARNING: {reason}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(display, "READY TO CAPTURE", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Board not fully detected.", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        cv2.putText(display, f"Captured Views: {len(calibrator.all_charuco_corners)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(display, "SPACE: Capture | R: Remove Last | C: Calibrate | Q: Quit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow("Intrinsic Calibration", display)
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27 or key == ord('q'):
            break
            
        elif key == 32: # SPACE
            if success and is_diverse:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                calibrator.commit_frame(corners, ids)
                cv2.imwrite(f"./{len(calibrator.all_charuco_corners)}_{timestamp}.png", frame)
                print(f"Captured frame {len(calibrator.all_charuco_corners)} ({len(corners)} corners)")
            elif not success:
                print("Cannot capture: Board not detected.")
            else:
                print(f"Cannot capture: {reason}")
                
        elif key == ord('r'):
            if calibrator.all_charuco_corners:
                calibrator.all_charuco_corners.pop()
                calibrator.all_charuco_ids.pop()
                print(f"Removed last capture. Total frames: {len(calibrator.all_charuco_corners)}")
                
        elif key == ord('c'):
            if len(calibrator.all_charuco_corners) < 3:
                print("Need at least 3 frames to calibrate.")
                continue
                
            print(f"\nCalibrating with {len(calibrator.all_charuco_corners)} frames...")
            try:
                rms = calibrator.calibrate()
                print(f"Calibration successful! RMS Reprojection Error: {rms:.4f} px")
                print(f"Mean Error: {np.mean(calibrator.per_view_errors):.4f} px")
                print(f"Max Error: {np.max(calibrator.per_view_errors):.4f} px")
                
                calibrator.save_calibration()
                print("Saved to camera_intrinsic_calibration.json")
                
                # Plot coverage map
                plt.figure(figsize=(10, 6))
                for corners in calibrator.all_charuco_corners:
                    x = [c[0][0] for c in corners]
                    y = [c[0][1] for c in corners]
                    plt.scatter(x, y, alpha=0.3, s=10)
                    
                plt.xlim(0, actual_w)
                plt.ylim(actual_h, 0)
                plt.title("Intrinsic Calibration Corner Coverage")
                plt.xlabel("Image U (px)")
                plt.ylabel("Image V (px)")
                plt.grid(True)
                os.makedirs("diagnostics", exist_ok=True)
                plt.savefig("diagnostics/intrinsic_calibration_coverage.png")
                plt.close()
                print("Saved coverage map: diagnostics/intrinsic_calibration_coverage.png")
                
                break
            except Exception as e:
                print(f"Calibration failed: {e}")

    cam.release()
    cv2.destroyAllWindows()
    try:
        ui.destroy()
    except:
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1C Intrinsic Calibration")
    parser.add_argument("--square_size", type=float, default=35.0)
    parser.add_argument("--marker_size", type=float, default=20.0)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--rows", type=int, default=7)
    args = parser.parse_args()
    
    run_intrinsic_calibration(args.square_size, args.marker_size, args.cols, args.rows)
