import cv2
import argparse
import tkinter as tk
import numpy as np
from planar_calibration import PlanarCalibration
from zoom_pan import ZoomPanController
from utils import CameraUI
from camera_intrinsic_calibration import IntrinsicCalibration

def test_live_camera(square_size, marker_size, cols, rows, ransac_threshold, undistort=False):
    print("=== LIVE CALIBRATION MODE (CHARUCO) ===")
    if undistort:
        print("[INFO] UNDISTORT MODE ENABLED")
        
    print("Press 'c' to capture calibration image and calculate homography.")
    print("Press 'q' to quit.")
    
    intrinsic = None
    if undistort:
        intrinsic = IntrinsicCalibration()
        try:
            intrinsic.load_calibration()
            print("Loaded intrinsic calibration successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to load intrinsics: {e}")
            return

    cam = cv2.VideoCapture(0, cv2.CAP_MSMF)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUY2'))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    
    actual_w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Initialize Camera UI (Loads focus & json config)
    ui = CameraUI(cam)
    
    calibrator = PlanarCalibration(square_size_mm=square_size, marker_size_mm=marker_size, 
                                   pattern_size=(cols, rows), ransac_threshold_mm=ransac_threshold)
    zoom_pan = ZoomPanController(window_name="Calibration Test", max_zoom=50.0)
    
    cv2.namedWindow("Calibration Test", cv2.WINDOW_NORMAL)
    
    calibrated = False
    last_mouse_x, last_mouse_y = 0, 0
    click_pts = []
    
    def mouse_track(event, x, y, flags, param):
        nonlocal last_mouse_x, last_mouse_y, click_pts, calibrated
        
        # Biarkan zoom_pan menangani zoom (scroll) dan pan (drag left click)
        zoom_pan.mouse_callback(event, x, y, flags, param)
        
        if event == cv2.EVENT_MOUSEMOVE:
            last_mouse_x, last_mouse_y = x, y
        elif event == cv2.EVENT_RBUTTONDOWN and calibrated:
            # Map koordinat zoomed window ke original frame coordinate
            # Note: OpenCV WINDOW_NORMAL callback x, y are strictly within the image shape, 
            # so get_original_coordinates works flawlessly regardless of actual window resizing.
            orig_x, orig_y = zoom_pan.get_original_coordinates(x, y, actual_w, actual_h)
            click_pts.append((orig_x, orig_y))
        elif event == cv2.EVENT_MBUTTONDOWN:
            click_pts.clear()
            
    cv2.setMouseCallback("Calibration Test", mouse_track)

    while True:
        try:
            ui.update()
        except tk.TclError:
            break

        ret, frame = cam.read()
        if not ret:
            break
            
        if undistort and intrinsic:
            try:
                frame = intrinsic.undistort_image(frame)
            except Exception as e:
                print(f"[ERROR] Undistortion failed: {e}")
                break
            
        display_frame = frame.copy()
            
        if calibrated:
            display_frame = calibrator.visualize_calibration(display_frame)
            try:
                orig_mouse_x, orig_mouse_y = zoom_pan.get_original_coordinates(last_mouse_x, last_mouse_y, actual_w, actual_h)
                
                # Tampilkan koordinat mouse
                x_mm, y_mm = calibrator.pixel_to_mm(orig_mouse_x, orig_mouse_y)
                text = f"Mouse: ({x_mm:.1f}, {y_mm:.1f}) mm"
                cv2.putText(display_frame, text, (int(orig_mouse_x)+5, int(orig_mouse_y)-5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
                cv2.circle(display_frame, (int(orig_mouse_x), int(orig_mouse_y)), 1, (255, 0, 255), -1)
                
                # Fitur penggaris interaktif (multiple independent lines)
                if len(click_pts) > 0:
                    for i in range(len(click_pts)):
                        pt = (int(click_pts[i][0]), int(click_pts[i][1]))
                        cv2.circle(display_frame, pt, 1, (0, 255, 0), -1)
                        
                        if i % 2 == 1:
                            prev_pt = (int(click_pts[i-1][0]), int(click_pts[i-1][1]))
                            cv2.line(display_frame, prev_pt, pt, (0, 255, 0), 1)
                            
                            p1_mm = calibrator.pixel_to_mm(*click_pts[i-1])
                            p2_mm = calibrator.pixel_to_mm(*click_pts[i])
                            dist = np.sqrt((p1_mm[0] - p2_mm[0])**2 + (p1_mm[1] - p2_mm[1])**2)
                            mid_x, mid_y = (prev_pt[0] + pt[0]) // 2, (prev_pt[1] + pt[1]) // 2
                            cv2.putText(display_frame, f"{dist:.2f} mm", (mid_x, mid_y - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    
                    # Live preview garis ke kursor jika jumlah titik ganjil
                    if len(click_pts) % 2 == 1:
                        last_pt = (int(click_pts[-1][0]), int(click_pts[-1][1]))
                        m_pt = (int(orig_mouse_x), int(orig_mouse_y))
                        cv2.line(display_frame, last_pt, m_pt, (0, 255, 0), 1)
                        p1_mm = calibrator.pixel_to_mm(*click_pts[-1])
                        p2_mm = calibrator.pixel_to_mm(orig_mouse_x, orig_mouse_y)
                        dist = np.sqrt((p1_mm[0] - p2_mm[0])**2 + (p1_mm[1] - p2_mm[1])**2)
                        cv2.putText(display_frame, f"{dist:.2f} mm", (m_pt[0], m_pt[1] - 15), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            except Exception as e:
                pass
                
        # Aplikasikan zoom & pan pada tahap akhir
        display_frame = zoom_pan.apply_zoom_and_pan(display_frame)

        if not calibrated:
            cv2.putText(display_frame, "Press 'C' when ChArUco board is visible", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Calibration Test", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            print("\n" + "="*50)
            print("PLANAR HOMOGRAPHY CALIBRATION")
            print("="*50)
            print(f"Image resolution      : {actual_w} x {actual_h}")
            
            corners, ids = calibrator.detect_pattern(frame)
            if corners is not None:
                print(f"Detected corners      : {calibrator.number_detected_corners}")
                print(f"RANSAC threshold      : {calibrator.ransac_threshold_mm:.3f} mm")
                
                cv_metrics = calibrator.run_cross_validation(corners, ids)
                print("\n--- Independent Cross Validation ---")
                print(f"Valid folds            : {cv_metrics['valid_folds']} / 5")
                print(f"Validation points      : {cv_metrics['total_validation_points']}")
                print(f"Mean X error           : {cv_metrics['cv_mean_error_x_mm']:.4f} mm")
                print(f"Mean Y error           : {cv_metrics['cv_mean_error_y_mm']:.4f} mm")
                print(f"Mean Euclidean error   : {cv_metrics['cv_mean_euclidean_error_mm']:.4f} mm")
                print(f"RMSE                   : {cv_metrics['cv_rmse_mm']:.4f} mm")
                print(f"Max error              : {cv_metrics['cv_max_error_mm']:.4f} mm")
                
                print("\n--- Known Distance Validation ---")
                dist_mae = cv_metrics['distance_mae_mm']
                dist_rmse = cv_metrics['distance_rmse_mm']
                dist_max = cv_metrics['distance_max_error_mm']
                print(f"Distance MAE           : {dist_mae:.4f} mm" if dist_mae is not None else "Distance MAE           : N/A")
                print(f"Distance RMSE          : {dist_rmse:.4f} mm" if dist_rmse is not None else "Distance RMSE          : N/A")
                print(f"Distance Max Error     : {dist_max:.4f} mm" if dist_max is not None else "Distance Max Error     : N/A")

                H, status = calibrator.calculate_homography(corners, ids)
                if H is not None:
                    fit_metrics = calibrator.validate_calibration(corners, ids)
                    calibrator.calibration_metrics = {
                        "cross_validation": cv_metrics,
                        "fit_residual": fit_metrics
                    }
                    
                    print("\n--- Final Homography Fit ---")
                    print(f"Final inliers          : {calibrator.number_final_inliers} / {calibrator.number_detected_corners}")
                    print(f"Fit mean error         : {fit_metrics['fit_mean_euclidean_error_mm']:.4f} mm")
                    print(f"Fit RMSE               : {fit_metrics['fit_rmse_mm']:.4f} mm")
                    print(f"Fit max error          : {fit_metrics['fit_max_error_mm']:.4f} mm")
                    
                    if undistort:
                        calibrator.calibration_metrics["is_undistorted"] = True
                        calibrator.calibration_metrics["intrinsic_file"] = "camera_intrinsic_calibration.json"
                        out_file = "homography_calibration_undistorted.json"
                        calibrator.save_calibration(filepath=out_file)
                        print(f"\nCalibration saved:\n{out_file}")
                    else:
                        calibrator.save_calibration()
                        print("\nCalibration saved:\nhomography_calibration.json")
                    calibrated = True
                else:
                    print("\nFailed to calculate homography.")
            else:
                print("ChArUco board not found. Ensure the whole board is visible and flat.")
                
    cam.release()
    cv2.destroyAllWindows()
    try:
        ui.destroy()
    except:
        pass

def test_static_image(image_path, square_size, marker_size, cols, rows, ransac_threshold, undistort=False):
    print(f"=== STATIC IMAGE CALIBRATION MODE: {image_path} ===")
    frame = cv2.imread(image_path)
    if frame is None:
        print("Error: Could not load image.")
        return
        
    if undistort:
        from camera_intrinsic_calibration import IntrinsicCalibration
        intrinsic = IntrinsicCalibration()
        intrinsic.load_calibration()
        frame = intrinsic.undistort_image(frame)
        
    calibrator = PlanarCalibration(square_size_mm=square_size, marker_size_mm=marker_size, 
                                   pattern_size=(cols, rows), ransac_threshold_mm=ransac_threshold)
                                   
    print("\n" + "="*50)
    print("PLANAR HOMOGRAPHY CALIBRATION")
    print("="*50)
    print(f"Image resolution      : {frame.shape[1]} x {frame.shape[0]}")
    
    corners, ids = calibrator.detect_pattern(frame)
    if corners is not None:
        print(f"Detected corners      : {calibrator.number_detected_corners}")
        print(f"RANSAC threshold      : {calibrator.ransac_threshold_mm:.3f} mm")
        
        cv_metrics = calibrator.run_cross_validation(corners, ids)
        print("\n--- Independent Cross Validation ---")
        print(f"Valid folds            : {cv_metrics['valid_folds']} / 5")
        print(f"Validation points      : {cv_metrics['total_validation_points']}")
        print(f"Mean X error           : {cv_metrics['cv_mean_error_x_mm']:.4f} mm")
        print(f"Mean Y error           : {cv_metrics['cv_mean_error_y_mm']:.4f} mm")
        print(f"Mean Euclidean error   : {cv_metrics['cv_mean_euclidean_error_mm']:.4f} mm")
        print(f"RMSE                   : {cv_metrics['cv_rmse_mm']:.4f} mm")
        print(f"Max error              : {cv_metrics['cv_max_error_mm']:.4f} mm")
        
        print("\n--- Known Distance Validation ---")
        dist_mae = cv_metrics['distance_mae_mm']
        dist_rmse = cv_metrics['distance_rmse_mm']
        dist_max = cv_metrics['distance_max_error_mm']
        print(f"Distance MAE           : {dist_mae:.4f} mm" if dist_mae is not None else "Distance MAE           : N/A")
        print(f"Distance RMSE          : {dist_rmse:.4f} mm" if dist_rmse is not None else "Distance RMSE          : N/A")
        print(f"Distance Max Error     : {dist_max:.4f} mm" if dist_max is not None else "Distance Max Error     : N/A")

        H, status = calibrator.calculate_homography(corners, ids)
        if H is not None:
            fit_metrics = calibrator.validate_calibration(corners, ids)
            calibrator.calibration_metrics = {
                "cross_validation": cv_metrics,
                "fit_residual": fit_metrics
            }
            
            print("\n--- Final Homography Fit ---")
            print(f"Final inliers          : {calibrator.number_final_inliers} / {calibrator.number_detected_corners}")
            print(f"Fit mean error         : {fit_metrics['fit_mean_euclidean_error_mm']:.4f} mm")
            print(f"Fit RMSE               : {fit_metrics['fit_rmse_mm']:.4f} mm")
            print(f"Fit max error          : {fit_metrics['fit_max_error_mm']:.4f} mm")
            
            calibrator.save_calibration()
            print("\nCalibration saved:\nhomography_calibration.json")
            
            vis_img = calibrator.visualize_calibration(frame, corners, ids)
            
            x_px, y_px = corners[0][0][0], corners[0][0][1]
            x_mm, y_mm = calibrator.pixel_to_mm(x_px, y_px)
            print(f"\nTest Pixel Corner 0 ({x_px:.1f}, {y_px:.1f}) -> Calculated MM ({x_mm:.2f}, {y_mm:.2f})")
            
            cv2.namedWindow("Result", cv2.WINDOW_NORMAL)
            cv2.imshow("Result", vis_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("\nFailed to calculate homography.")
    else:
        print("Failed to detect ChArUco board.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Planar Homography Calibration (ChArUco)")
    parser.add_argument("--image", type=str, help="Path to static calibration image. If not provided, webcam is used.")
    parser.add_argument("--square_size", type=float, default=35.0, help="Physical size of one checkerboard square in mm.")
    parser.add_argument("--marker_size", type=float, default=20.0, help="Physical size of the ArUco marker inside the square in mm.")
    parser.add_argument("--cols", type=int, default=5, help="Number of squares per row (X axis).")
    parser.add_argument("--rows", type=int, default=7, help="Number of squares per column (Y axis).")
    parser.add_argument("--ransac_threshold_mm", type=float, default=0.5, help="RANSAC threshold in mm.")
    parser.add_argument("--undistort", action="store_true", help="Use intrinsic calibration to undistort images before calibration.")
    
    args = parser.parse_args()
    
    if args.image:
        test_static_image(args.image, args.square_size, args.marker_size, args.cols, args.rows, args.ransac_threshold_mm, args.undistort)
    else:
        test_live_camera(args.square_size, args.marker_size, args.cols, args.rows, args.ransac_threshold_mm, args.undistort)
