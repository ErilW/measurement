import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import json

def run_diagnostics(frame, rois, measurer, args, output_prefix="real_diagnostic"):
    if not rois:
        print("No ROIs selected for diagnostics.")
        return
        
    print(f"\n========================================")
    print(f"RUNNING DEEP DIAGNOSTICS ON {len(rois)} HOLE(S)")
    print(f"========================================")
    
    os.makedirs("diagnostics", exist_ok=True)
    
    for i, roi in enumerate(rois):
        print(f"\n--- Diagnostic for Hole {i+1} ---")
        prefix = f"diagnostics/{output_prefix}_hole_{i+1}"
        
        # Run Pixel Measurement
        fit_px = measurer.measure_hole(
            frame, roi=roi,
            gaussian_kernel=args.gaussian_kernel,
            threshold_mode=args.threshold_mode,
            threshold_value=args.threshold_value,
            invert=args.invert,
            min_area=args.min_area,
            max_area=args.max_area if args.max_area > 0 else None,
            min_circularity=args.min_circularity,
            method="pixel"
        )
        
        # Run Subpixel Measurement
        fit_sub = measurer.measure_hole(
            frame, roi=roi,
            gaussian_kernel=args.gaussian_kernel,
            threshold_mode=args.threshold_mode,
            threshold_value=args.threshold_value,
            invert=args.invert,
            min_area=args.min_area,
            max_area=args.max_area if args.max_area > 0 else None,
            min_circularity=args.min_circularity,
            method="subpixel"
        )
        
        if "error" in fit_px or "error" in fit_sub:
            print(f"Measurement failed for hole {i+1}. Skipping.")
            continue
            
        # TASK 1: PIXEL-SPACE DIAGNOSTICS
        # Calculate pixel-space circles by fitting circle directly to pixel coords
        pts_px = fit_px['contour_px']
        pts_sub = fit_sub['contour_px']
        
        # Simple least-squares circle fit in pixel space
        def fit_circle_2d(pts):
            x = pts[:, 0]
            y = pts[:, 1]
            A = np.c_[x, y, np.ones(len(x))]
            b = x**2 + y**2
            c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            cx = c[0] / 2
            cy = c[1] / 2
            r = np.sqrt(c[2] + cx**2 + cy**2)
            return cx, cy, r
            
        cx_p, cy_p, r_p = fit_circle_2d(pts_px)
        cx_s, cy_s, r_s = fit_circle_2d(pts_sub)
        
        d_p = 2 * r_p
        d_s = 2 * r_s
        
        print("\n[TASK 1] Pixel-Space Diagnostics:")
        print(f"  Pixel D     : {d_p:.4f} px")
        print(f"  Subpixel D  : {d_s:.4f} px")
        print(f"  Delta D     : {d_s - d_p:+.4f} px")
        print(f"  Pixel R     : {r_p:.4f} px")
        print(f"  Subpixel R  : {r_s:.4f} px")
        print(f"  Delta R     : {r_s - r_p:+.4f} px")
        
        # TASK 2 & 3: PROFILE INSPECTION & OTSU CROSSING
        metrics = fit_sub.get('subpixel_metrics', {})
        profiles = metrics.get('profiles_debug', [])
        
        if not profiles:
            print("No profiles_debug found in metrics!")
            continue
            
        # Get actual Otsu threshold used
        rx, ry, rw, rh = roi
        roi_img = frame[ry:ry+rh, rx:rx+rw]
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        if args.gaussian_kernel > 0:
            gray = cv2.GaussianBlur(gray, (args.gaussian_kernel, args.gaussian_kernel), 0)
        
        if args.threshold_mode == "otsu":
            otsu_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            otsu_val = args.threshold_value
            
        print(f"\n[TASK 3] Otsu Threshold Value: {otsu_val}")
        
        # Evenly select ~24 profiles
        n_prof = len(profiles)
        step = max(1, n_prof // 24)
        selected_profiles = profiles[::step][:24]
        
        otsu_dists = []
        grad_dists = []
        grad_to_otsu = []
        peak_dists = []
        
        for p in selected_profiles:
            offsets = p['offsets']
            prof = p['profile']
            
            # Find Otsu crossing
            crossing_offset = None
            for j in range(len(prof) - 1):
                if (prof[j] - otsu_val) * (prof[j+1] - otsu_val) <= 0:
                    denom = (prof[j+1] - prof[j])
                    if abs(denom) > 1e-5:
                        t = (otsu_val - prof[j]) / denom
                        crossing_offset = offsets[j] + t * (offsets[j+1] - offsets[j])
                    else:
                        crossing_offset = offsets[j]
                    break
            
            if crossing_offset is not None:
                otsu_dists.append(crossing_offset)
                grad_dists.append(p['edge_offset'])
                grad_to_otsu.append(p['edge_offset'] - crossing_offset)
                
            peak_dists.append(p['edge_offset'])
            
        if otsu_dists:
            otsu_dists = np.array(otsu_dists)
            grad_dists = np.array(grad_dists)
            grad_to_otsu = np.array(grad_to_otsu)
            
            print("\n[TASK 3] Otsu Crossing vs Gradient Edge (Distances from Contour):")
            print(f"  Otsu - Contour  : Mean={np.mean(otsu_dists):+.4f}  Med={np.median(otsu_dists):+.4f}  Std={np.std(otsu_dists):.4f}")
            print(f"  Grad - Contour  : Mean={np.mean(grad_dists):+.4f}  Med={np.median(grad_dists):+.4f}  Std={np.std(grad_dists):.4f}")
            print(f"  Grad - Otsu     : Mean={np.mean(grad_to_otsu):+.4f}  Med={np.median(grad_to_otsu):+.4f}  Std={np.std(grad_to_otsu):.4f}")
            
        # TASK 5: SEARCH PEAK BEHAVIOR
        peak_dists = np.array(peak_dists)
        search_radius = abs(profiles[0]['offsets'][0])
        near_bound = np.sum(np.abs(peak_dists) > (search_radius - 0.5))
        
        print("\n[TASK 5] Search Peak Behavior:")
        print(f"  Search radius   : {search_radius} px")
        print(f"  Peak Distance   : Mean={np.mean(peak_dists):+.4f}  Med={np.median(peak_dists):+.4f}  Std={np.std(peak_dists):.4f}")
        print(f"  Min/Max Peak    : {np.min(peak_dists):+.4f} / {np.max(peak_dists):+.4f}")
        print(f"  Near boundary % : {near_bound / len(peak_dists) * 100:.1f}%")
        
        # TASK 6: RADIAL CONSISTENCY
        sub_radii = np.sqrt((pts_sub[:,0] - cx_p)**2 + (pts_sub[:,1] - cy_p)**2)
        px_radii = np.sqrt((pts_px[:,0] - cx_p)**2 + (pts_px[:,1] - cy_p)**2)
        if len(sub_radii) == len(px_radii):
            rad_disp = sub_radii - px_radii
            angles = np.arctan2(pts_sub[:,1] - cy_p, pts_sub[:,0] - cx_p) * 180 / np.pi
            angles[angles < 0] += 360
            
            print("\n[TASK 6] Radial Consistency:")
            print(f"  Mean(Sub_R - Px_R)    : {np.mean(rad_disp):+.4f} px")
            print(f"  Expected (0.5*Delta_D): {0.5 * (d_s - d_p):+.4f} px")
            
            sectors = np.zeros(12)
            counts = np.zeros(12)
            for j, a in enumerate(angles):
                bin_idx = int(a // 30) % 12
                sectors[bin_idx] += rad_disp[j]
                counts[bin_idx] += 1
                
            print("  Sector angular displacements (px):")
            for j in range(12):
                if counts[j] > 0:
                    print(f"    {j*30:03d}-{j*30+30:03d} deg : {sectors[j]/counts[j]:+.4f} px")
                    
        # TASK 4: PLOTS
        print("\n[TASK 4] Saving plots to disk...")
        plot_profiles = selected_profiles[::max(1, len(selected_profiles)//8)][:8]
        fig, axes = plt.subplots(4, 2, figsize=(12, 16))
        axes = axes.flatten()
        
        for j, p in enumerate(plot_profiles):
            ax = axes[j]
            offs = p['offsets']
            prof = p['profile']
            grad = p['gradient']
            
            ax.plot(offs, prof, 'k.-', label="Intensity")
            ax.plot(offs, grad, 'g.-', label="Gradient", alpha=0.5)
            
            ax.axvline(0, color='r', linestyle='--', label="Contour (0)")
            ax.axvline(p['edge_offset'], color='b', linestyle='-', label="Subpixel Edge")
            
            crossing_offset = None
            for k in range(len(prof) - 1):
                if (prof[k] - otsu_val) * (prof[k+1] - otsu_val) <= 0:
                    denom = (prof[k+1] - prof[k])
                    if abs(denom) > 1e-5:
                        t = (otsu_val - prof[k]) / denom
                        crossing_offset = offs[k] + t * (offs[k+1] - offs[k])
                    else:
                        crossing_offset = offs[k]
                    break
            
            if crossing_offset is not None:
                ax.axvline(crossing_offset, color='orange', linestyle=':', label="Otsu Crossing")
                ax.axhline(otsu_val, color='orange', linestyle=':', alpha=0.5)
                
            ax.set_title(f"Point {j+1}: ({p['px']:.1f}, {p['py']:.1f})")
            ax.legend()
            ax.grid(True)
            
        plt.tight_layout()
        plt.savefig(f"{prefix}_profiles.png")
        plt.close()
        print(f"Saved {prefix}_profiles.png")
        
        report = {
            "d_p": d_p, "d_s": d_s, "d_delta": d_s - d_p,
            "otsu_mean": float(np.mean(otsu_dists)) if len(otsu_dists)>0 else None,
            "grad_mean": float(np.mean(grad_dists)) if len(grad_dists)>0 else None,
            "grad_to_otsu_mean": float(np.mean(grad_to_otsu)) if len(grad_to_otsu)>0 else None,
            "peak_mean": float(np.mean(peak_dists)),
            "peak_near_bound_pct": float(near_bound / len(peak_dists) * 100),
            "rad_mean": float(np.mean(rad_disp)) if 'rad_disp' in locals() else None
        }
        with open(f"{prefix}_report.json", "w") as f:
            json.dump(report, f, indent=4)
        print(f"Saved {prefix}_report.json")
