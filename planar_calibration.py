import cv2
import numpy as np
import json
import os

class PlanarCalibration:
    def __init__(self, square_size_mm=35.0, marker_size_mm=20.0, pattern_size=(5, 7), 
                 dict_type=cv2.aruco.DICT_6X6_250, ransac_threshold_mm=0.5, refine_charuco_corners=True):
        """
        pattern_size: tuple (cols, rows) of squares of the Charuco board.
        square_size_mm: physical size of a square in millimeters.
        marker_size_mm: physical size of a marker in millimeters.
        """
        self.square_size_mm = float(square_size_mm)
        self.marker_size_mm = float(marker_size_mm)
        self.pattern_size = pattern_size
        self.ransac_threshold_mm = float(ransac_threshold_mm)
        self.refine_charuco_corners = refine_charuco_corners
        self.H = None  
        self.H_inv = None 
        
        self.image_width = None
        self.image_height = None
        self.number_detected_corners = 0
        self.number_final_inliers = 0
        self.calibration_metrics = {}
        
        self.dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
        self.board = cv2.aruco.CharucoBoard(self.pattern_size, self.square_size_mm, self.marker_size_mm, self.dictionary)
        self.charuco_detector = cv2.aruco.CharucoDetector(self.board)
        
    def detect_pattern(self, image):
        """
        Finds the Charuco corners in the image.
        Optionally refines them using cornerSubPix.
        Returns the corners and their IDs.
        """
        if self.image_height is None or self.image_width is None:
            self.image_height, self.image_width = image.shape[:2]

        charuco_corners, charuco_ids, marker_corners, marker_ids = self.charuco_detector.detectBoard(image)
        
        if charuco_corners is not None and len(charuco_corners) > 3:
            if self.refine_charuco_corners:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
                # Small window suitable for calibration targets
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
                charuco_corners = cv2.cornerSubPix(gray, charuco_corners, (5, 5), (-1, -1), criteria)
            
            self.number_detected_corners = len(charuco_corners)
            return charuco_corners, charuco_ids
        
        self.number_detected_corners = 0
        return None, None

    def run_cross_validation(self, image_points, charuco_ids):
        """
        Performs 5-fold cross validation. 
        Estimates temporary H with 80% points, validates on 20% held-out points.
        Returns cross-validation metrics and distance metrics.
        """
        import random
        rng = random.Random(42) # fixed deterministic seed
        
        all_obj_pts = self.board.getChessboardCorners()
        
        points = [(image_points[i].reshape(2), all_obj_pts[charuco_ids.ravel()[i]][:2]) for i in range(len(charuco_ids))]
        rng.shuffle(points)
        
        n = len(points)
        fold_size = max(1, n // 5)
        
        diffs_list = []
        measured_dists = []
        true_dists = []
        valid_folds = 0
        
        for fold in range(5):
            start = fold * fold_size
            end = (fold + 1) * fold_size if fold < 4 else n
            
            test_points = points[start:end]
            train_points = points[:start] + points[end:]
            
            if len(train_points) < 4 or len(test_points) < 1:
                continue
                
            train_img = np.array([p[0] for p in train_points], dtype=np.float32)
            train_obj = np.array([p[1] for p in train_points], dtype=np.float32)
            test_img = np.array([p[0] for p in test_points], dtype=np.float32)
            test_obj = np.array([p[1] for p in test_points], dtype=np.float32)
            
            # Temporary homography for validation fold
            H_temp, _ = cv2.findHomography(train_img, train_obj, cv2.RANSAC, self.ransac_threshold_mm)
            if H_temp is None:
                continue
                
            valid_folds += 1
            pred_obj = cv2.perspectiveTransform(test_img.reshape(-1, 1, 2), H_temp).reshape(-1, 2)
            diffs_list.append(pred_obj - test_obj)
            
            if len(test_points) >= 2:
                for i in range(len(test_points)):
                    for j in range(i + 1, len(test_points)):
                        measured_dists.append(np.linalg.norm(pred_obj[i] - pred_obj[j]))
                        true_dists.append(np.linalg.norm(test_obj[i] - test_obj[j]))
                        
        metrics = {
            "valid_folds": valid_folds,
            "total_validation_points": 0,
            "cv_mean_error_x_mm": 0.0,
            "cv_mean_error_y_mm": 0.0,
            "cv_mean_euclidean_error_mm": 0.0,
            "cv_rmse_mm": 0.0,
            "cv_max_error_mm": 0.0,
            "distance_mae_mm": None,
            "distance_rmse_mm": None,
            "distance_max_error_mm": None
        }
        
        if diffs_list:
            all_diffs = np.vstack(diffs_list)
            errors_x = np.abs(all_diffs[:, 0])
            errors_y = np.abs(all_diffs[:, 1])
            distances = np.linalg.norm(all_diffs, axis=1)
            
            metrics["total_validation_points"] = len(distances)
            metrics["cv_mean_error_x_mm"] = float(np.mean(errors_x))
            metrics["cv_mean_error_y_mm"] = float(np.mean(errors_y))
            metrics["cv_mean_euclidean_error_mm"] = float(np.mean(distances))
            metrics["cv_rmse_mm"] = float(np.sqrt(np.mean(distances**2)))
            metrics["cv_max_error_mm"] = float(np.max(distances))
            
        if measured_dists:
            m_arr = np.array(measured_dists)
            t_arr = np.array(true_dists)
            dist_errors = np.abs(m_arr - t_arr)
            metrics["distance_mae_mm"] = float(np.mean(dist_errors))
            metrics["distance_rmse_mm"] = float(np.sqrt(np.mean(dist_errors**2)))
            metrics["distance_max_error_mm"] = float(np.max(dist_errors))
            
        return metrics

    def calculate_homography(self, image_points, charuco_ids):
        """
        Calculates the FINAL homography matrix from all detected points.
        """
        all_obj_pts = self.board.getChessboardCorners()
        
        # Get physical coordinates for detected corners (X, Y only)
        obj_pts = np.array([all_obj_pts[i] for i in charuco_ids.ravel()], dtype=np.float32)[:, :2]
        img_pts = image_points.reshape(-1, 2)
        
        self.H, status = cv2.findHomography(img_pts, obj_pts, cv2.RANSAC, self.ransac_threshold_mm)
        if self.H is not None:
            self.H_inv = np.linalg.inv(self.H)
            self.number_final_inliers = int(np.sum(status))
        else:
            self.number_final_inliers = 0
            
        return self.H, status

    def validate_calibration(self, image_points, charuco_ids):
        """
        Calculates the fitting residual error of the final homography.
        """
        if self.H is None:
            raise ValueError("Homography matrix not calculated.")
            
        all_obj_pts = self.board.getChessboardCorners()
        obj_pts = np.array([all_obj_pts[i] for i in charuco_ids.ravel()], dtype=np.float32)[:, :2]
        img_pts = image_points.reshape(-1, 2)
        
        transformed_pts = cv2.perspectiveTransform(img_pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)
        
        errors_x = np.abs(transformed_pts[:, 0] - obj_pts[:, 0])
        errors_y = np.abs(transformed_pts[:, 1] - obj_pts[:, 1])
        
        distances = np.linalg.norm(transformed_pts - obj_pts, axis=1)
        
        metrics = {
            "fit_mean_error_x_mm": float(np.mean(errors_x)),
            "fit_mean_error_y_mm": float(np.mean(errors_y)),
            "fit_max_error_mm": float(np.max(distances)),
            "fit_mean_euclidean_error_mm": float(np.mean(distances)),
            "fit_rmse_mm": float(np.sqrt(np.mean(distances**2)))
        }
        return metrics

    def validate_runtime_image(self, frame):
        """Ensures the frame matches the calibrated resolution."""
        if self.image_width is None or self.image_height is None:
            return True
            
        h, w = frame.shape[:2]
        if w != self.image_width or h != self.image_height:
            print(f"[WARNING] Calibration resolution mismatch! Calibrated at {self.image_width}x{self.image_height}, but frame is {w}x{h}.")
            return False
        return True

    def pixel_to_mm(self, x_pixel, y_pixel):
        """Transforms a pixel coordinate (x, y) to physical (X, Y) in mm."""
        if self.H is None:
            raise ValueError("Homography matrix not calculated or loaded.")
        
        pt = np.array([[[float(x_pixel), float(y_pixel)]]])
        transformed = cv2.perspectiveTransform(pt, self.H)
        return transformed[0][0][0], transformed[0][0][1]

    def mm_to_pixel(self, x_mm, y_mm):
        """Transforms a physical coordinate (X, Y) in mm to pixel (x, y)."""
        if self.H_inv is None:
            raise ValueError("Inverse Homography matrix not available.")
            
        pt = np.array([[[float(x_mm), float(y_mm)]]])
        transformed = cv2.perspectiveTransform(pt, self.H_inv)
        return transformed[0][0][0], transformed[0][0][1]

    def save_calibration(self, filepath="homography_calibration.json"):
        """Saves homography and metadata to JSON."""
        if self.H is None:
            return False
            
        data = {
            "square_size_mm": self.square_size_mm,
            "marker_size_mm": self.marker_size_mm,
            "pattern_size": self.pattern_size,
            "ransac_threshold_mm": self.ransac_threshold_mm,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "number_detected_corners": self.number_detected_corners,
            "number_final_inliers": self.number_final_inliers,
            "H": self.H.tolist(),
            "calibration_metrics": self.calibration_metrics
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)
        return True

    def load_calibration(self, filepath="homography_calibration.json"):
        """Loads homography from JSON."""
        if os.path.exists(filepath):
            with open(filepath, "r") as f:
                data = json.load(f)
            self.square_size_mm = data.get("square_size_mm", self.square_size_mm)
            self.marker_size_mm = data.get("marker_size_mm", 20.0)
            self.pattern_size = tuple(data.get("pattern_size", self.pattern_size))
            self.ransac_threshold_mm = data.get("ransac_threshold_mm", 0.5)
            self.image_width = data.get("image_width", None)
            self.image_height = data.get("image_height", None)
            self.number_detected_corners = data.get("number_detected_corners", 0)
            self.number_final_inliers = data.get("number_final_inliers", 0)
            self.calibration_metrics = data.get("calibration_metrics", {})
            self.H = np.array(data["H"], dtype=np.float64)
            self.H_inv = np.linalg.inv(self.H)
            
            # Recreate board if sizes changed
            self.board = cv2.aruco.CharucoBoard(self.pattern_size, self.square_size_mm, self.marker_size_mm, self.dictionary)
            self.charuco_detector = cv2.aruco.CharucoDetector(self.board)
            return True
        return False

    def visualize_calibration(self, image, image_points=None, charuco_ids=None):
        """
        Draws the detected corners and a 2D coordinate grid (axes) using the homography.
        Returns the annotated image.
        """
        vis_img = image.copy()
        
        # Draw corners if provided
        if image_points is not None and charuco_ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(vis_img, image_points, charuco_ids)
            
        # Draw physical axes at origin (0,0) and a small grid
        if self.H_inv is not None:
            origin_px = self.mm_to_pixel(0, 0)
            x_axis_px = self.mm_to_pixel(self.square_size_mm * 3, 0)
            y_axis_px = self.mm_to_pixel(0, self.square_size_mm * 3)
            
            origin = (int(origin_px[0]), int(origin_px[1]))
            pt_x = (int(x_axis_px[0]), int(x_axis_px[1]))
            pt_y = (int(y_axis_px[0]), int(y_axis_px[1]))
            
            # Draw X axis (Red)
            cv2.arrowedLine(vis_img, origin, pt_x, (0, 0, 255), 1, tipLength=0.1)
            cv2.putText(vis_img, "X", (pt_x[0]+5, pt_x[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Draw Y axis (Green)
            cv2.arrowedLine(vis_img, origin, pt_y, (0, 255, 0), 1, tipLength=0.1)
            cv2.putText(vis_img, "Y", (pt_y[0], pt_y[1]+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw a sample grid based on square size
            for i in range(1, 4):
                p1 = self.mm_to_pixel(i * self.square_size_mm, 0)
                p2 = self.mm_to_pixel(i * self.square_size_mm, 3 * self.square_size_mm)
                cv2.line(vis_img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 255, 255), 1)
                
                p1 = self.mm_to_pixel(0, i * self.square_size_mm)
                p2 = self.mm_to_pixel(3 * self.square_size_mm, i * self.square_size_mm)
                cv2.line(vis_img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 255, 255), 1)
                
        return vis_img
