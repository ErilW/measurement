import re

with open('object_measurement.py', 'r') as f:
    content = f.read()

# Replace extract_boundary_subpixel
new_subpixel = '''    def extract_boundary_subpixel(self, gray, contour,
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

            gradient = np.abs(np.diff(profile))

            if len(gradient) < 3:
                continue
                
            # Restrict peak search to +/- 2 pixels to avoid drifting
            grad_offsets = offsets[:-1] + np.diff(offsets) / 2.0
            valid_mask = np.abs(grad_offsets) <= 2.0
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
                    delta = (g_prev - g_next) / denom
                else:
                    delta = 0.0
            else:
                delta = 0.0

            edge_offset_idx = peak_idx + 0.5 + delta
            t = edge_offset_idx / (normal_sample_count - 1)
            edge_offset = offsets[0] + t * (offsets[-1] - offsets[0])

            sub_x = px + edge_offset * normal[0]
            sub_y = py + edge_offset * normal[1]

            subpixel_pts.append([sub_x, sub_y])
            signed_displacements.append(edge_offset)
            
            # Store normals for debug visualization (every 10th point)
            if len(subpixel_pts) % 10 == 0:
                normals_debug.append((px, py, normal[0], normal[1]))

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
            "fractional_ratio": float(np.sum(np.abs(sd) > 0.01) / len(sd) * 100),
            "normals_debug": normals_debug
        }
        
        return np.array(subpixel_pts, dtype=np.float32), metrics'''

pattern1 = re.compile(r'    def extract_boundary_subpixel\(.*?(?=    # -{66}\n    # Coordinate transformation)', re.DOTALL)
content = pattern1.sub(new_subpixel + '\n', content)

# Now replace extract_boundary_pixel to match tuple return
new_pixel = '''    def extract_boundary_pixel(self, contour):
        """
        Extract pixel-level boundary points from a contour.
        """
        pts = contour.reshape(-1, 2).astype(np.float32)
        return pts, {}'''

pattern2 = re.compile(r'    def extract_boundary_pixel\(.*?(?=    def extract_boundary_subpixel)', re.DOTALL)
content = pattern2.sub(new_pixel + '\n', content)

# Update measure_hole to unpack metrics
new_measure = '''        # Get boundary points
        if method == "subpixel":
            boundary_px_roi, subpixel_metrics = self.extract_boundary_subpixel(
                gray, contour,
                search_radius=subpixel_search_radius,
                normal_sample_count=subpixel_sample_count)
        else:
            # Baseline
            boundary_px_roi, subpixel_metrics = self.extract_boundary_pixel(contour)'''

pattern3 = re.compile(r'        # Get boundary points.*?            boundary_px_roi, mean_disp = self\.extract_boundary_pixel\(contour\)', re.DOTALL)
content = pattern3.sub(new_measure, content)

# Update dictionary output in measure_hole
new_dict = '''        fit["contour_mm"] = boundary_mm
        fit["contour_info"] = contour_info
        fit["roi_used"] = roi
        fit["method"] = method
        fit["subpixel_metrics"] = subpixel_metrics
        fit["preprocessing_ms"] = (t_preprocess - t_start) * 1000.0'''

pattern4 = re.compile(r'        fit\["contour_mm"\].*?        fit\["preprocessing_ms"\] = \(t_preprocess - t_start\) \* 1000\.0', re.DOTALL)
content = pattern4.sub(new_dict, content)

with open('object_measurement.py', 'w') as f:
    f.write(content)
