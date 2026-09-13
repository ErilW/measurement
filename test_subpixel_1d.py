import math
import numpy as np

def subpixel_estimator_1d(profile, search_radius=5):
    """
    Direct extraction of the gradient/interpolation logic from ObjectMeasurement.
    Returns (estimated_offset, peak_idx, delta, gradient)
    """
    n = len(profile)
    offsets = np.linspace(-search_radius, search_radius, n)
    
    gradient = np.zeros(n, dtype=np.float64)
    gradient[1:-1] = np.abs(profile[2:] - profile[:-2]) / 2.0
    gradient[0] = np.abs(profile[1] - profile[0])
    gradient[-1] = np.abs(profile[-1] - profile[-2])
    
    valid_mask = np.abs(offsets) <= 2.0
    masked_gradient = np.where(valid_mask, gradient, 0.0)

    peak_idx = int(np.argmax(masked_gradient))
    if masked_gradient[peak_idx] == 0:
        return 0.0, peak_idx, 0.0, gradient
        
    if 0 < peak_idx < n - 1:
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
    t = edge_offset_idx / (n - 1)
    edge_offset = offsets[0] + t * (offsets[-1] - offsets[0])
    
    return edge_offset, peak_idx, delta, gradient


def generate_edge(x_coords, x_true, sigma, polarity="dark_to_bright"):
    """
    Generates a continuous 1D edge sampled at x_coords.
    Uses ERF for exact Gaussian-blurred step convolution.
    """
    if polarity == "dark_to_bright":
        bg, contrast = 0.0, 255.0
    else:
        bg, contrast = 255.0, -255.0
        
    # Prevent div by zero if sigma=0
    if sigma <= 0:
        # Ideal step
        profile = np.where(x_coords > x_true, bg + contrast, bg)
    else:
        z = (x_coords - x_true) / (np.sqrt(2.0) * sigma)
        vectorized_erf = np.vectorize(math.erf)
        profile = bg + contrast * 0.5 * (1.0 + vectorized_erf(z))
        
    return profile


def run_1d_validation():
    print("=" * 60)
    print("  PART B & C: 1D EDGE VALIDATION")
    print("=" * 60)
    
    # We simulate a search window centered at x=50.
    # The 'integer contour' is assumed to be exactly at x=50.
    # Therefore the subpixel estimator's `offset=0` aligns with x=50.
    search_radius = 5
    n_samples = 11
    x_center = 50.0
    x_coords = np.linspace(x_center - search_radius, x_center + search_radius, n_samples)
    
    x_trues = [50.10, 50.25, 50.50, 50.75, 50.90, 49.90, 49.50, 49.10]
    polarities = ["dark_to_bright", "bright_to_dark"]
    sigmas = [0.5, 0.8, 1.2, 1.5]
    
    results = []
    
    # Detailed output for one specific case to verify math (PART C)
    print("--- PART C: Mathematical Verification ---")
    x_true_test = 50.25
    sigma_test = 1.2
    profile_test = generate_edge(x_coords, x_true_test, sigma_test, "dark_to_bright")
    est_off, p_idx, delta, grad = subpixel_estimator_1d(profile_test, search_radius)
    x_est_test = x_center + est_off
    
    print(f"Test case: x_true={x_true_test}, sigma={sigma_test}, dark_to_bright")
    print("x_coords :", [f"{x:.2f}" for x in x_coords])
    print("profile  :", [f"{v:.1f}" for v in profile_test])
    print("gradient :", [f"{g:.2f}" for g in grad])
    print(f"Peak idx : {p_idx} (x={x_coords[p_idx]:.2f})")
    print(f"g[-1]    : {grad[p_idx-1]:.2f}")
    print(f"g[0]     : {grad[p_idx]:.2f}")
    print(f"g[+1]    : {grad[p_idx+1]:.2f}")
    print(f"Delta    : {delta:.4f}")
    print(f"Est offset: {est_off:.4f} -> x_est={x_est_test:.4f}")
    print(f"Error    : {x_est_test - x_true_test:+.4f}\n")
    
    # Full sweep (PART B)
    for pol in polarities:
        for sig in sigmas:
            errors = []
            for xt in x_trues:
                prof = generate_edge(x_coords, xt, sig, pol)
                est_off, _, _, _ = subpixel_estimator_1d(prof, search_radius)
                x_est = x_center + est_off
                err = x_est - xt
                errors.append(err)
                results.append((xt, x_est, err, abs(err), pol, sig))
                
            errors = np.array(errors)
            print(f"Pol: {pol:14s} | Sig: {sig:.1f} | Mean Signed Err: {np.mean(errors):+.4f} | MAE: {np.mean(np.abs(errors)):.4f} | RMSE: {np.sqrt(np.mean(errors**2)):.4f} | Max Abs: {np.max(np.abs(errors)):.4f}")
            
    print("\n--- Aggregate Results ---")
    all_errs = np.array([r[2] for r in results])
    print(f"Mean Signed Err : {np.mean(all_errs):+.4f} px")
    print(f"MAE             : {np.mean(np.abs(all_errs)):.4f} px")
    print(f"RMSE            : {np.sqrt(np.mean(all_errs**2)):.4f} px")
    print(f"Max Abs Err     : {np.max(np.abs(all_errs)):.4f} px")

if __name__ == "__main__":
    run_1d_validation()
