"""
Stage 2 - Baseline Object Measurement Module

Provides pixel-level contour detection and geometric measurement
using an existing planar homography (from Stage 1).

Pipeline:
    image -> grayscale -> threshold -> contour extraction
    -> pixel boundary points -> homography -> physical XY mm
    -> least-squares circle fit -> diameter mm

Does NOT implement subpixel edge localization.
Does NOT use global mm/pixel scaling.
"""

import cv2
import numpy as np
import time


class ObjectMeasurement:
    """
    Measures geometric features of a workpiece using pixel-level
    contour detection and planar homography transformation.
    """

    def __init__(self, H, H_inv=None):
        """
        Parameters
        ----------
        H : np.ndarray (3x3)
            Homography matrix mapping pixel (u,v) -> physical (X,Y) mm.
        H_inv : np.ndarray (3x3), optional
            Inverse homography (mm -> pixel). Computed if not provided.
        """
        if H is None:
            raise ValueError("Homography matrix H must not be None.")
        self.H = np.array(H, dtype=np.float64)
        if H_inv is not None:
            self.H_inv = np.array(H_inv, dtype=np.float64)
        else:
            self.H_inv = np.linalg.inv(self.H)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def preprocess(self, image, gaussian_kernel=0, threshold_mode="otsu",
                   threshold_value=127, invert=False):
        """
        Convert to grayscale, optionally blur, then threshold.

        Parameters
        ----------
        image : BGR image
        gaussian_kernel : int
            Kernel size for Gaussian blur. 0 = disabled.
            Must be odd and >= 3 if enabled.
        threshold_mode : str
            "otsu" or "binary"
        threshold_value : int
            Threshold value for binary mode (ignored for Otsu).
        invert : bool
            If True, invert threshold (dark object on bright background).

        Returns
        -------
        gray : grayscale image
        binary : thresholded binary image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if gaussian_kernel >= 3:
            k = gaussian_kernel if gaussian_kernel % 2 == 1 else gaussian_kernel + 1
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

        if threshold_mode == "otsu":
            _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, threshold_value, 255, thresh_type)

        return gray, binary

    # ------------------------------------------------------------------
    # Contour Extraction
    # ------------------------------------------------------------------
    def extract_contours(self, binary, min_area=100, max_area=None):
        """
        Find external contours and filter by area.

        Returns
        -------
        contours : list of contours sorted by area (largest first)
        areas : list of corresponding areas
        """
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        filtered = []
        areas = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            if max_area is not None and area > max_area:
                continue
            filtered.append(cnt)
            areas.append(area)

        # Sort by area descending
        if filtered:
            paired = sorted(zip(areas, filtered), key=lambda x: -x[0])
            areas, filtered = zip(*paired)
            areas = list(areas)
            filtered = list(filtered)

        return filtered, areas

    def select_best_hole_contour(self, contours, areas,
                                  min_circularity=0.5):
        """
        From a list of contours, select the best circular hole candidate.

        Uses circularity = 4*pi*A / P^2 to filter.

        Returns
        -------
        contour : the best contour or None
        info : dict with area, perimeter, circularity, n_points
        """
        best = None
        best_info = None
        best_circularity = -1

        for cnt, area in zip(contours, areas):
            perimeter = cv2.arcLength(cnt, True)
            if perimeter < 1e-6:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            if circularity < min_circularity:
                continue
            if circularity > best_circularity:
                best_circularity = circularity
                best = cnt
                best_info = {
                    "area_px": area,
                    "perimeter_px": perimeter,
                    "circularity": circularity,
                    "n_points": len(cnt),
                }

        return best, best_info

    # ------------------------------------------------------------------
    # Boundary point extraction (pixel-level baseline)
    # ------------------------------------------------------------------
    def extract_boundary_pixel(self, contour):
        """
        Extract pixel-level boundary points from a contour.
        """
        pts = contour.reshape(-1, 2).astype(np.float32)
        return pts, {}
    def extract_boundary_subpixel(self, gray, contour,
                                   search_radius=5,
                                   normal_sample_count=11):
        """
        Stage 3: Refine pixel-level contour to subpixel precision.
        """
        pts = contour.reshape(-1, 2).astype(np.float64)
        n = len(pts)

        if n < 5:
            return pts.astype(np.float32), {}

        h, w = gray.shape[:2]

        if normal_sample_count < 3:
            normal_sample_count = 3
        if normal_sample_count % 2 == 0:
            normal_sample_count += 1

        offsets = np.linspace(-search_radius, search_radius, normal_sample_count)

        subpixel_pts = []
        signed_displacements = []
        normals_debug = []
        profiles_debug = []
        
        centroid = np.mean(pts, axis=0)

        for i in range(n):
            ip = (i + 1) % n
            im = (i - 1) % n
            tangent = pts[ip] - pts[im]
            tang_len = np.linalg.norm(tangent)
            if tang_len < 1e-6:
                continue

            normal = np.array([-tangent[1], tangent[0]]) / tang_len
            
            # Force outward normal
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

            # Compute 1D gradient magnitude using central differences
            # to align gradient exactly with the sample points.
            gradient = np.zeros(normal_sample_count, dtype=np.float64)
            gradient[1:-1] = np.abs(profile[2:] - profile[:-2]) / 2.0
            # For the endpoints, use forward/backward diff
            gradient[0] = np.abs(profile[1] - profile[0])
            gradient[-1] = np.abs(profile[-1] - profile[-2])

            if len(gradient) < 3:
                continue
                
            # Restrict peak search to +/- 2 pixels to avoid drifting
            valid_mask = np.abs(offsets) <= 2.0
            masked_gradient = np.where(valid_mask, gradient, 0.0)

            peak_idx = np.argmax(masked_gradient)
            if masked_gradient[peak_idx] == 0:
                continue

            if 0 < peak_idx < len(gradient) - 1:
                g_prev = gradient[peak_idx - 1]
                g_curr = gradient[peak_idx]
                g_next = gradient[peak_idx + 1]
                denom = 2.0 * (2.0 * g_curr - g_prev - g_next)
                if abs(denom) > 1e-10:
                    delta = (g_next - g_prev) / denom
                else:
                    delta = 0.0
            else:
                delta = 0.0

            edge_offset_idx = peak_idx + delta
            t = edge_offset_idx / (normal_sample_count - 1)
            edge_offset = offsets[0] + t * (offsets[-1] - offsets[0])

            sub_x = px + edge_offset * normal[0]
            sub_y = py + edge_offset * normal[1]

            subpixel_pts.append([sub_x, sub_y])
            signed_displacements.append(edge_offset)
            
            # Store normals for debug visualization (every 10th point)
            if len(subpixel_pts) % 10 == 0:
                normals_debug.append((px, py, normal[0], normal[1]))
                
            profiles_debug.append({
                "px": px, "py": py, "nx": normal[0], "ny": normal[1],
                "offsets": offsets.copy(), "profile": profile.copy(),
                "gradient": gradient.copy(), "peak_idx": peak_idx,
                "edge_offset": edge_offset, "sub_x": sub_x, "sub_y": sub_y
            })

        if not subpixel_pts:
            return pts.astype(np.float32), {}

        sd = np.array(signed_displacements)
        metrics = {
            "mean_signed_disp_px": float(np.mean(sd)),
            "mean_abs_disp_px": float(np.mean(np.abs(sd))),
            "min_signed_disp_px": float(np.min(sd)),
            "max_signed_disp_px": float(np.max(sd)),
            "pct_inward": float(np.sum(sd < 0) / len(sd) * 100),
            "pct_outward": float(np.sum(sd > 0) / len(sd) * 100),
            "fractional_ratio": float(np.sum(np.abs(sd) > 1e-5) / len(sd) * 100),
            "normals_debug": normals_debug,
            "profiles_debug": profiles_debug
        }
        
        return np.array(subpixel_pts, dtype=np.float32), metrics
    # ------------------------------------------------------------------
    # Coordinate transformation
    # ------------------------------------------------------------------
    def transform_points_to_mm(self, points_px):
        """
        Transform Nx2 pixel coordinates to physical XY in mm
        using the homography matrix.

        Parameters
        ----------
        points_px : np.ndarray (Nx2) pixel coordinates

        Returns
        -------
        points_mm : np.ndarray (Nx2) physical coordinates in mm
        """
        if points_px is None or len(points_px) == 0:
            raise ValueError("No points to transform.")
        pts = np.array(points_px, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H)
        return transformed.reshape(-1, 2)

    def transform_points_to_pixel(self, points_mm):
        """
        Transform Nx2 physical XY mm coordinates back to pixel
        using the inverse homography.

        Parameters
        ----------
        points_mm : np.ndarray (Nx2) physical coordinates in mm

        Returns
        -------
        points_px : np.ndarray (Nx2) pixel coordinates
        """
        if points_mm is None or len(points_mm) == 0:
            raise ValueError("No points to transform.")
        pts = np.array(points_mm, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H_inv)
        return transformed.reshape(-1, 2)

    # ------------------------------------------------------------------
    # Circle fitting (algebraic least-squares)
    # ------------------------------------------------------------------
    @staticmethod
    def fit_circle_least_squares(points_mm):
        """
        Fit a circle to 2D points using algebraic least-squares.

        Model: x^2 + y^2 + A*x + B*y + C = 0
        Rearranged: A*x + B*y + C = -(x^2 + y^2)

        Parameters
        ----------
        points_mm : np.ndarray (Nx2) physical coordinates

        Returns
        -------
        result : dict with keys:
            center_x_mm, center_y_mm, radius_mm, diameter_mm,
            residuals (Nx1), radial_mae_mm, radial_rmse_mm,
            radial_max_mm, radial_std_mm, n_points
            Returns None if fitting fails.
        """
        pts = np.array(points_mm, dtype=np.float64)
        if pts.shape[0] < 3:
            return None

        x = pts[:, 0]
        y = pts[:, 1]

        # Build system: [x, y, 1] * [A, B, C]^T = -(x^2 + y^2)
        A_mat = np.column_stack([x, y, np.ones_like(x)])
        b_vec = -(x**2 + y**2)

        # Solve using least squares
        result, residuals, rank, sv = np.linalg.lstsq(A_mat, b_vec, rcond=None)

        A_coeff, B_coeff, C_coeff = result

        cx = -A_coeff / 2.0
        cy = -B_coeff / 2.0
        r_sq = cx**2 + cy**2 - C_coeff

        if r_sq <= 0:
            return None

        radius = np.sqrt(r_sq)
        if radius <= 0:
            return None

        # Calculate radial residuals
        distances = np.sqrt((x - cx)**2 + (y - cy)**2)
        radial_residuals = distances - radius

        radial_abs = np.abs(radial_residuals)
        mae = float(np.mean(radial_abs))
        rmse = float(np.sqrt(np.mean(radial_residuals**2)))
        max_err = float(np.max(radial_abs))
        std = float(np.std(radial_residuals))

        return {
            "center_x_mm": float(cx),
            "center_y_mm": float(cy),
            "radius_mm": float(radius),
            "diameter_mm": float(2.0 * radius),
            "residuals": radial_residuals,
            "radial_mae_mm": mae,
            "radial_rmse_mm": rmse,
            "radial_max_mm": max_err,
            "radial_std_mm": std,
            "n_points": len(pts),
        }

    # ------------------------------------------------------------------
    # Full single-hole measurement pipeline
    # ------------------------------------------------------------------
    def measure_hole(self, image, roi=None,
                     gaussian_kernel=0,
                     threshold_mode="otsu",
                     threshold_value=127,
                     invert=False,
                     min_area=100,
                     max_area=None,
                     min_circularity=0.5,
                     method="pixel",
                     subpixel_search_radius=5,
                     subpixel_sample_count=11):
        """
        Full pipeline: preprocess -> contour -> transform -> fit circle.

        Parameters
        ----------
        image : BGR or grayscale image (full original frame)
        roi : tuple (x, y, w, h) in original-frame pixel coordinates, or None
        gaussian_kernel : int
        threshold_mode : str ("otsu" or "binary")
        threshold_value : int
        invert : bool
        min_area : float (minimum contour area in pixels)
        max_area : float or None
        min_circularity : float (0..1)
        method : str ("pixel" or "subpixel")
        subpixel_search_radius : int
        subpixel_sample_count : int

        Returns
        -------
        result : dict or None
            On success contains circle fit results plus:
            contour_px (original-frame), contour_mm, roi_used,
            preprocessing_time_ms, total_time_ms, contour_info
        """
        t_start = time.perf_counter()

        # Crop ROI if specified (work on copy)
        if roi is not None:
            rx, ry, rw, rh = roi
            if rw <= 0 or rh <= 0:
                return {"error": "Invalid ROI dimensions."}
            roi_img = image[ry:ry+rh, rx:rx+rw].copy()
            offset_x, offset_y = rx, ry
        else:
            roi_img = image
            offset_x, offset_y = 0, 0

        # Preprocess
        gray, binary = self.preprocess(roi_img, gaussian_kernel,
                                        threshold_mode, threshold_value,
                                        invert)

        t_preprocess = time.perf_counter()

        # Extract contours
        contours, areas = self.extract_contours(binary, min_area, max_area)

        if not contours:
            return {"error": "No valid contours found."}

        # Select best circular contour
        contour, contour_info = self.select_best_hole_contour(
            contours, areas, min_circularity)

        if contour is None:
            return {"error": "No contour meets circularity threshold."}

        # Get boundary points
        if method == "subpixel":
            boundary_px_roi, subpixel_metrics = self.extract_boundary_subpixel(
                gray, contour,
                search_radius=subpixel_search_radius,
                normal_sample_count=subpixel_sample_count)
        else:
            # Baseline
            boundary_px_roi, subpixel_metrics = self.extract_boundary_pixel(contour)

        # Convert ROI-local coordinates back to original-frame coordinates
        boundary_px = boundary_px_roi.copy()
        boundary_px[:, 0] += offset_x
        boundary_px[:, 1] += offset_y

        # Transform to physical mm using homography
        boundary_mm = self.transform_points_to_mm(boundary_px)

        # Fit circle in physical domain
        fit = self.fit_circle_least_squares(boundary_mm)

        if fit is None:
            return {"error": "Circle fitting failed (degenerate data)."}

        t_end = time.perf_counter()

        fit["contour_px"] = boundary_px
        fit["contour_mm"] = boundary_mm
        fit["contour_info"] = contour_info
        fit["roi_used"] = roi
        fit["method"] = method
        fit["subpixel_metrics"] = subpixel_metrics
        fit["preprocessing_ms"] = (t_preprocess - t_start) * 1000.0
        fit["total_time_ms"] = (t_end - t_start) * 1000.0
        fit["debug_gray"] = gray
        fit["debug_binary"] = binary

        return fit

    # ------------------------------------------------------------------
    # Visualization helpers
    # ------------------------------------------------------------------
    def generate_fitted_circle_pixels(self, fit_result, n_draw_points=360):
        """
        Generate pixel-space points along the fitted circle for
        geometrically consistent visualization.

        Creates physical points around the fitted circle, then maps
        them back to pixel coordinates using H_inv.
        """
        cx = fit_result["center_x_mm"]
        cy = fit_result["center_y_mm"]
        r = fit_result["radius_mm"]

        theta = np.linspace(0, 2 * np.pi, n_draw_points, endpoint=False)
        circle_mm = np.column_stack([
            cx + r * np.cos(theta),
            cy + r * np.sin(theta)
        ])

        circle_px = self.transform_points_to_pixel(circle_mm)
        return circle_px.astype(np.int32)

    def generate_center_pixel(self, fit_result):
        """Map fitted center from mm back to pixel coordinates."""
        cx = fit_result["center_x_mm"]
        cy = fit_result["center_y_mm"]
        pt_mm = np.array([[cx, cy]], dtype=np.float64)
        pt_px = self.transform_points_to_pixel(pt_mm)
        return int(pt_px[0, 0]), int(pt_px[0, 1])

    # ------------------------------------------------------------------
    # Reference comparison
    # ------------------------------------------------------------------
    @staticmethod
    def compare_to_reference(measured_diameter_mm, reference_mm):
        """
        Compare measured diameter to an independent reference measurement.

        Parameters
        ----------
        measured_diameter_mm : float
        reference_mm : float (must be > 0)

        Returns
        -------
        dict with signed_error_mm, absolute_error_mm, relative_error_pct
        """
        if reference_mm is None or reference_mm <= 0:
            return None
        signed = measured_diameter_mm - reference_mm
        absolute = abs(signed)
        relative = (absolute / reference_mm) * 100.0
        return {
            "signed_error_mm": signed,
            "absolute_error_mm": absolute,
            "relative_error_pct": relative,
        }
