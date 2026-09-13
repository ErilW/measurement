import cv2
import numpy as np
import math
from object_measurement import ObjectMeasurement

def generate_analytical_circle(shape, cx, cy, r, sigma, polarity="dark_to_bright"):
    """
    Generate an analytical Gaussian-blurred continuous circle.
    Distance from (cx, cy) to pixel center (x, y) determines the intensity via ERF.
    """
    h, w = shape[:2]
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    
    d = np.sqrt((x_coords - cx)**2 + (y_coords - cy)**2)
    
    if polarity == "dark_to_bright":
        # Hole is dark (inside circle, d < r, z < 0), bg is bright (outside, d > r, z > 0)
        bg, contrast = 0.0, 255.0
    else:
        # Hole is bright (inside circle, d < r, z < 0), bg is dark (outside, d > r, z > 0)
        bg, contrast = 255.0, -255.0

    if sigma <= 0:
        img_float = np.where(d > r, bg, bg + contrast)
    else:
        z = (d - r) / (np.sqrt(2.0) * sigma)
        vectorized_erf = np.vectorize(math.erf)
        img_float = bg + contrast * 0.5 * (1.0 + vectorized_erf(z))
        
    # Replicate to 3 channels since measure_hole expects BGR
    img = np.clip(img_float, 0, 255).astype(np.uint8)
    img_bgr = cv2.merge([img, img, img])
    return img_bgr

def run_analytical_validation():
    print("=" * 60)
    print("  PART D-G: ANALYTICAL CIRCLE VALIDATION")
    print("=" * 60)
    
    # We use identity homography for pixel-space validation
    H = np.eye(3, dtype=np.float64)
    measurer = ObjectMeasurement(H)
    
    cases = [
        {"name": "Case A (Integer)", "cx": 250.00, "cy": 250.00, "r": 80.00},
        {"name": "Case B (Fractional)", "cx": 250.25, "cy": 249.70, "r": 80.35},
        {"name": "Case C (Half-pixel)", "cx": 250.50, "cy": 250.50, "r": 80.50},
        {"name": "Case D (Small)", "cx": 250.10, "cy": 249.90, "r": 40.25}
    ]
    
    polarities = ["dark_to_bright", "bright_to_dark"]
    sigmas = [0.8, 1.2, 1.5]
    
    results = []
    
    for case in cases:
        cx_true, cy_true, r_true = case["cx"], case["cy"], case["r"]
        true_diameter = 2 * r_true
        
        for pol in polarities:
            for sig in sigmas:
                img = generate_analytical_circle((500, 500, 3), cx_true, cy_true, r_true, sig, pol)
                
                # measure_hole expects invert=True if the hole is DARK (to make it white).
                invert = (pol == "dark_to_bright")
                
                fit_px = measurer.measure_hole(
                    img, roi=None, threshold_mode="otsu", 
                    invert=invert, min_area=100, min_circularity=0.5, method="pixel"
                )
                
                fit_sub = measurer.measure_hole(
                    img, roi=None, threshold_mode="otsu", 
                    invert=invert, min_area=100, min_circularity=0.5, method="subpixel"
                )
                
                if "error" in fit_px or "error" in fit_sub:
                    print(f"Skipping failed case: {case['name']} {pol} {sig}")
                    continue
                
                # Pixel stats
                px_d = fit_px['diameter_mm']
                px_cx = fit_px['center_x_mm']
                px_cy = fit_px['center_y_mm']
                px_d_err = px_d - true_diameter
                px_abs_err = abs(px_d_err)
                
                # Subpixel stats
                sub_d = fit_sub['diameter_mm']
                sub_cx = fit_sub['center_x_mm']
                sub_cy = fit_sub['center_y_mm']
                sub_d_err = sub_d - true_diameter
                sub_abs_err = abs(sub_d_err)
                
                improvement = px_abs_err - sub_abs_err
                
                # Displacement & Radial Error Diagnostics (Part F & G)
                metrics = fit_sub.get('subpixel_metrics', {})
                normals = metrics.get('normals_debug', [])
                
                # Check normal direction correctness against analytical center
                correct_normals = 0
                for (px, py, nx, ny) in normals:
                    rad_x = px - cx_true
                    rad_y = py - cy_true
                    if (nx * rad_x + ny * rad_y) > 0:
                        correct_normals += 1
                normal_correctness_pct = (correct_normals / len(normals) * 100) if normals else 0.0
                
                # True radial error of subpixel points vs analytical center
                sub_pts = fit_sub['contour_px']
                sub_dists = np.sqrt((sub_pts[:, 0] - cx_true)**2 + (sub_pts[:, 1] - cy_true)**2)
                sub_rad_errs = sub_dists - r_true
                
                px_pts = fit_px['contour_px']
                px_dists = np.sqrt((px_pts[:, 0] - cx_true)**2 + (px_pts[:, 1] - cy_true)**2)
                px_rad_errs = px_dists - r_true
                
                res = {
                    "case": case["name"], "pol": pol, "sig": sig,
                    "px_d_err": px_d_err, "sub_d_err": sub_d_err,
                    "px_abs_err": px_abs_err, "sub_abs_err": sub_abs_err,
                    "improvement": improvement,
                    "mean_signed_disp": metrics.get("mean_signed_disp_px", 0),
                    "pct_inward": metrics.get("pct_inward", 0),
                    "pct_outward": metrics.get("pct_outward", 0),
                    "sub_mean_rad_err": np.mean(sub_rad_errs),
                    "px_mean_rad_err": np.mean(px_rad_errs),
                    "normal_correctness": normal_correctness_pct
                }
                results.append(res)
                
                # Print one detailed case
                if case["name"] == "Case B (Fractional)" and pol == "dark_to_bright" and sig == 1.2:
                    print("\n--- Detailed Case B Example ---")
                    print(f"True D : {true_diameter:.4f} px (cx={cx_true}, cy={cy_true})")
                    print(f"Px D   : {px_d:.4f} px (err: {px_d_err:+.4f})")
                    print(f"Sub D  : {sub_d:.4f} px (err: {sub_d_err:+.4f})")
                    print(f"Improvement: {improvement:+.4f} px")
                    print(f"Mean Normal Disp     : {res['mean_signed_disp']:+.4f} px")
                    print(f"Inward / Outward %   : {res['pct_inward']:.1f}% / {res['pct_outward']:.1f}%")
                    print(f"Sub Mean Radial Err  : {res['sub_mean_rad_err']:+.4f} px")
                    print(f"Px Mean Radial Err   : {res['px_mean_rad_err']:+.4f} px")
                    print(f"Normals Correct (Out): {res['normal_correctness']:.1f}%")
                    print("-------------------------------\n")
                    
    # Aggregation
    px_errs = np.array([r["px_d_err"] for r in results])
    sub_errs = np.array([r["sub_d_err"] for r in results])
    px_abs = np.array([r["px_abs_err"] for r in results])
    sub_abs = np.array([r["sub_abs_err"] for r in results])
    
    improved_cases = np.sum(sub_abs < px_abs)
    worse_cases = np.sum(sub_abs > px_abs)
    total_cases = len(results)
    
    print("\n============================================================")
    print("  AGGREGATE RESULTS (ALL CASES, POLARITIES, BLURS)")
    print("============================================================")
    print("PIXEL BASELINE:")
    print(f"  Mean Signed Err : {np.mean(px_errs):+.4f} px")
    print(f"  MAE             : {np.mean(px_abs):.4f} px")
    print(f"  RMSE            : {np.sqrt(np.mean(px_errs**2)):.4f} px")
    print(f"  Max Abs Err     : {np.max(px_abs):.4f} px")
    
    print("\nSUBPIXEL:")
    print(f"  Mean Signed Err : {np.mean(sub_errs):+.4f} px")
    print(f"  MAE             : {np.mean(sub_abs):.4f} px")
    print(f"  RMSE            : {np.sqrt(np.mean(sub_errs**2)):.4f} px")
    print(f"  Max Abs Err     : {np.max(sub_abs):.4f} px")
    
    print(f"\nIMPROVEMENT:")
    print(f"  Subpixel improved   : {improved_cases} / {total_cases} cases ({(improved_cases/total_cases*100):.1f}%)")
    print(f"  Subpixel got worse  : {worse_cases} / {total_cases} cases ({(worse_cases/total_cases*100):.1f}%)")
    
    # Check normal orientation correctness across all
    mean_nc = np.mean([r["normal_correctness"] for r in results])
    print(f"\n  Mean Normal Outward Correctness: {mean_nc:.2f}%")

if __name__ == "__main__":
    run_analytical_validation()
