import cv2
import numpy as np
import json
import os
from datetime import datetime

class IntrinsicCalibration:
    def __init__(self, square_size_mm=35.0, marker_size_mm=20.0, pattern_size=(5, 7), dict_type=cv2.aruco.DICT_6X6_250):
        self.square_size_mm = float(square_size_mm)
        self.marker_size_mm = float(marker_size_mm)
        self.pattern_size = pattern_size
        
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
        self.board = cv2.aruco.CharucoBoard(self.pattern_size, self.square_size_mm, self.marker_size_mm, self.dictionary)
        self.charuco_detector = cv2.aruco.CharucoDetector(self.board)
        
        self.all_charuco_corners = []
        self.all_charuco_ids = []
        self.image_size = None  # (width, height)
        
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibration_rms = None
        self.per_view_errors = []
        
    def add_frame(self, image):
        """Detect corners and add to calibration set."""
        if self.image_size is None:
            self.image_size = (image.shape[1], image.shape[0])
        elif self.image_size != (image.shape[1], image.shape[0]):
            raise ValueError(f"Resolution mismatch! Expected {self.image_size}, got {(image.shape[1], image.shape[0])}")
            
        charuco_corners, charuco_ids, _, _ = self.charuco_detector.detectBoard(image)
        
        if charuco_corners is not None and len(charuco_corners) > 6:
            # OpenCV 5 breaking change: detectBoard returns corners as (N, 2) and ids as (N,).
            # drawDetectedCornersCharuco requires corners (N, 1, 2) and ids (N, 1) so that
            # Mat::total() matches on both sides of the internal assertion.
            charuco_corners = charuco_corners.reshape(-1, 1, 2).astype(np.float32)
            charuco_ids = charuco_ids.reshape(-1, 1).astype(np.int32)

            # Subpixel refinement (operates on (N, 1, 2) fine)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
            charuco_corners = cv2.cornerSubPix(gray, charuco_corners, (5, 5), (-1, -1), criteria)
            
            return True, charuco_corners, charuco_ids
        return False, None, None
        
    def check_diversity(self, new_corners, new_ids):
        """
        Robust check to avoid duplicate frames using Centroid, Scale/Area, and Rotation.
        Returns (is_diverse, reason).
        """
        if not self.all_charuco_corners:
            return True, "First frame"
            
        new_pts = np.array([c[0] for c in new_corners], dtype=np.float32)
        new_rect = cv2.minAreaRect(new_pts)
        new_centroid = np.array(new_rect[0])
        new_area = new_rect[1][0] * new_rect[1][1]
        new_angle = new_rect[2]
        
        # Thresholds
        CENTROID_TH = 30.0    # pixels
        AREA_RATIO_TH = 0.15  # 15% change in area
        ANGLE_TH = 5.0        # degrees
        
        for ext_corners in self.all_charuco_corners:
            ext_pts = np.array([c[0] for c in ext_corners], dtype=np.float32)
            ext_rect = cv2.minAreaRect(ext_pts)
            ext_centroid = np.array(ext_rect[0])
            ext_area = ext_rect[1][0] * ext_rect[1][1]
            ext_angle = ext_rect[2]
            
            dist = np.linalg.norm(new_centroid - ext_centroid)
            
            # Area ratio (handle 0 just in case)
            if ext_area > 0 and new_area > 0:
                area_ratio = abs(new_area - ext_area) / max(ext_area, new_area)
            else:
                area_ratio = 1.0
                
            # Angle difference (handle modulo 90 due to minAreaRect)
            angle_diff = abs(new_angle - ext_angle) % 90
            angle_diff = min(angle_diff, 90 - angle_diff)
            
            if dist < CENTROID_TH and area_ratio < AREA_RATIO_TH and angle_diff < ANGLE_TH:
                return False, f"Duplicate: dist={dist:.1f}px, area_diff={area_ratio*100:.1f}%, rot_diff={angle_diff:.1f}deg"
                    
        return True, "Adequate diversity"

    def commit_frame(self, corners, ids):
        self.all_charuco_corners.append(corners)
        self.all_charuco_ids.append(ids)

    def calibrate(self):
        """Runs the OpenCV intrinsic calibration."""
        if len(self.all_charuco_corners) < 5:
            raise ValueError("Not enough diverse frames to calibrate. Need at least 5.")
            
        all_obj_pts = self.board.getChessboardCorners()
        
        obj_points_list = []
        img_points_list = []
        
        for corners, ids in zip(self.all_charuco_corners, self.all_charuco_ids):
            obj_pts = np.array([all_obj_pts[i[0]] for i in ids], dtype=np.float32)
            obj_points_list.append(obj_pts)
            img_points_list.append(corners)
            
        # Pinhole model calibration
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points_list, img_points_list, self.image_size, None, None
        )
        
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.calibration_rms = ret
        
        # Calculate per-view reprojection error
        self.per_view_errors = []
        for i in range(len(obj_points_list)):
            imgpoints2, _ = cv2.projectPoints(obj_points_list[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
            error = cv2.norm(img_points_list[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            self.per_view_errors.append(float(error))
            
        return ret
        
    def save_calibration(self, filepath="camera_intrinsic_calibration.json"):
        if self.camera_matrix is None:
            return False
            
        data = {
            "square_size_mm": self.square_size_mm,
            "marker_size_mm": self.marker_size_mm,
            "pattern_size": list(self.pattern_size),
            "image_width": self.image_size[0],
            "image_height": self.image_size[1],
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "calibration_rms": self.calibration_rms,
            "mean_reprojection_error": float(np.mean(self.per_view_errors)),
            "max_reprojection_error": float(np.max(self.per_view_errors)),
            "per_view_errors": self.per_view_errors,
            "number_of_views": len(self.all_charuco_corners),
            "timestamp": datetime.now().isoformat()
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)
        return True
        
    def load_calibration(self, filepath="camera_intrinsic_calibration.json"):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Intrinsic calibration file not found: {filepath}")
            
        with open(filepath, "r") as f:
            data = json.load(f)
            
        self.square_size_mm = data["square_size_mm"]
        self.marker_size_mm = data["marker_size_mm"]
        self.pattern_size = tuple(data["pattern_size"])
        self.image_size = (data["image_width"], data["image_height"])
        
        self.camera_matrix = np.array(data["camera_matrix"])
        self.dist_coeffs = np.array(data["dist_coeffs"])
        self.calibration_rms = data["calibration_rms"]
        self.per_view_errors = data.get("per_view_errors", [])
        return True
        
    def undistort_image(self, image):
        if self.camera_matrix is None:
            raise ValueError("Intrinsics not loaded.")
        h, w = image.shape[:2]
        if (w, h) != self.image_size:
            raise ValueError(f"Resolution mismatch during undistortion! Expected {self.image_size}, got {(w, h)}")
            
        return cv2.undistort(image, self.camera_matrix, self.dist_coeffs)
        
    def undistort_points(self, points):
        if self.camera_matrix is None:
            raise ValueError("Intrinsics not loaded.")
        
        pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
        undistorted_norm = cv2.undistortPoints(pts, self.camera_matrix, self.dist_coeffs)
        
        undistorted = []
        for p in undistorted_norm:
            x, y = p[0]
            u = self.camera_matrix[0,0] * x + self.camera_matrix[0,2]
            v = self.camera_matrix[1,1] * y + self.camera_matrix[1,2]
            undistorted.append([u, v])
            
        return np.array(undistorted, dtype=np.float32).reshape(-1, 2)
