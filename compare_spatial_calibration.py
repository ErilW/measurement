import os
import json
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from camera_intrinsic_calibration import IntrinsicCalibration

def get_latest_csv(pipeline):
    files = glob.glob(f"results/spatial_calibration_validation_{pipeline}_*.csv")
    if not files:
        # Fallback to try and find the old generic naming (Stage 1B)
        if pipeline == "raw":
            generic = glob.glob("results/spatial_calibration_validation_20*.csv")
            generic = [f for f in generic if "raw" not in f and "undistorted" not in f]
            if generic:
                return max(generic, key=os.path.getmtime)
        return None
    return max(files, key=os.path.getmtime)

def plot_displacement_map(intrinsic, output_path="diagnostics/lens_distortion_displacement_map.png"):
    w, h = intrinsic.image_size
    grid_x, grid_y = np.meshgrid(np.linspace(0, w-1, 30), np.linspace(0, h-1, 20))
    pts = np.vstack([grid_x.ravel(), grid_y.ravel()]).T.astype(np.float32)
    undistorted_pts = intrinsic.undistort_points(pts)
    displacements = np.linalg.norm(undistorted_pts - pts, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.quiver(pts[:, 0], pts[:, 1], 
               (undistorted_pts[:, 0] - pts[:, 0]), 
               (undistorted_pts[:, 1] - pts[:, 1]), 
               displacements, angles='xy', scale_units='xy', scale=1, cmap='jet')
    
    plt.colorbar(label='Displacement Magnitude (pixels)')
    plt.xlim(0, w)
    plt.ylim(h, 0)
    plt.title("Lens Distortion Displacement Map")
    plt.xlabel("Image X (px)")
    plt.ylabel("Image Y (px)")
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.savefig(output_path)
    plt.close()
    
    print(f"Max Displacement: {np.max(displacements):.2f} px")
    print(f"Mean Displacement: {np.mean(displacements):.2f} px")

def calculate_stats(df, common_regions):
    # Filter to only common regions
    df = df[df['region'].isin(common_regions)]
    
    stats = {}
    stats['pooled_samples'] = len(df)
    stats['pooled_mean_signed'] = df['signed_error'].mean()
    stats['pooled_mae'] = df['absolute_error'].mean()
    stats['pooled_rmse'] = np.sqrt((df['signed_error']**2).mean())
    stats['pooled_max_abs'] = df['absolute_error'].max()
    
    # Per region
    region_stats = {}
    for r in common_regions:
        r_df = df[df['region'] == r]
        if len(r_df) > 0:
            region_stats[r] = {
                'samples': len(r_df),
                'mean_signed': r_df['signed_error'].mean(),
                'mae': r_df['absolute_error'].mean(),
                'rmse': np.sqrt((r_df['signed_error']**2).mean()),
                'max_abs': r_df['absolute_error'].max()
            }
            
    stats['regions'] = region_stats
    
    # Macro stats
    if region_stats:
        stats['macro_mean_signed'] = np.mean([v['mean_signed'] for v in region_stats.values()])
        stats['macro_mae'] = np.mean([v['mae'] for v in region_stats.values()])
        stats['macro_mean_rmse'] = np.mean([v['rmse'] for v in region_stats.values()])
    else:
        stats['macro_mean_signed'] = float('nan')
        stats['macro_mae'] = float('nan')
        stats['macro_mean_rmse'] = float('nan')
        
    return stats

def compare():
    print("=== SPATIAL CALIBRATION COMPARISON (STAGE 1B vs 1C) ===\n")
    
    raw_csv = get_latest_csv("raw")
    undist_csv = get_latest_csv("undistorted")
    
    if not raw_csv or not undist_csv:
        print(f"[ERROR] Missing required CSVs. Found RAW: {raw_csv}, UNDISTORTED: {undist_csv}")
        return
        
    print(f"RAW CSV         : {raw_csv}")
    print(f"UNDISTORTED CSV : {undist_csv}")
    
    df_raw = pd.read_csv(raw_csv)
    df_und = pd.read_csv(undist_csv)
    
    COMMON_REGIONS = [
        "CENTER", "TOP_LEFT", "TOP_RIGHT", 
        "BOTTOM_LEFT", "BOTTOM_RIGHT", 
        "HOLE_SMALL_AREA", "HOLE_LARGE_AREA"
    ]
    
    raw_stats = calculate_stats(df_raw, COMMON_REGIONS)
    und_stats = calculate_stats(df_und, COMMON_REGIONS)
    
    print("\n[PER REGION MAE (mm)]")
    print(f"{'REGION':<20} {'RAW MAE':<12} {'UNDIST MAE':<12} {'CHANGE %':<10}")
    
    for r in COMMON_REGIONS:
        if r in raw_stats['regions'] and r in und_stats['regions']:
            r_raw = raw_stats['regions'][r]['mae']
            r_und = und_stats['regions'][r]['mae']
            imp_pct = 100 * (r_raw - r_und) / r_raw if r_raw > 0 else 0
            print(f"{r:<20} {r_raw:<12.4f} {r_und:<12.4f} {imp_pct:>+8.1f}%")
            
    print("\n[MACRO COMPARISON] (Region-Weighted)")
    mac_raw = raw_stats['macro_mae']
    mac_und = und_stats['macro_mae']
    mac_imp = 100 * (mac_raw - mac_und) / mac_raw if mac_raw > 0 else 0
    print(f"RAW macro MAE           : {mac_raw:.4f} mm")
    print(f"UNDISTORTED macro MAE   : {mac_und:.4f} mm")
    print(f"Improvement %           : {mac_imp:+.1f}%")
    print(f"RAW macro signed err    : {raw_stats['macro_mean_signed']:+.4f} mm")
    print(f"UNDIST macro signed err : {und_stats['macro_mean_signed']:+.4f} mm")
    print(f"RAW mean regional RMSE  : {raw_stats['macro_mean_rmse']:.4f} mm")
    print(f"UNDIST mean regional RMSE: {und_stats['macro_mean_rmse']:.4f} mm")
    
    print("\n[POOLED COMPARISON] (Sample-Weighted)")
    print("WARNING: Pooled values are affected by unequal regional sample counts.")
    print(f"RAW pooled samples      : {raw_stats['pooled_samples']}")
    print(f"UNDIST pooled samples   : {und_stats['pooled_samples']}")
    print(f"RAW pooled MAE          : {raw_stats['pooled_mae']:.4f} mm")
    print(f"UNDISTORTED pooled MAE  : {und_stats['pooled_mae']:.4f} mm")
    print(f"RAW pooled RMSE         : {raw_stats['pooled_rmse']:.4f} mm")
    print(f"UNDISTORTED pooled RMSE : {und_stats['pooled_rmse']:.4f} mm")
    print(f"RAW max abs             : {raw_stats['pooled_max_abs']:.4f} mm")
    print(f"UNDISTORTED max abs     : {und_stats['pooled_max_abs']:.4f} mm")
        
    print("\n[LOCAL MM/PX SPATIAL VARIANCE]")
    if 'local_mm_per_px_x' in df_raw.columns and 'local_mm_per_px_x' in df_und.columns:
        r_var = df_raw[df_raw['region'].isin(COMMON_REGIONS)]['local_mm_per_px_x'].std()
        u_var = df_und[df_und['region'].isin(COMMON_REGIONS)]['local_mm_per_px_x'].std()
        print(f"RAW local scale std dev         : {r_var:.8f}")
        print(f"UNDISTORTED local scale std dev : {u_var:.8f}")
        
    # Generate displacement map
    try:
        intrinsic = IntrinsicCalibration()
        intrinsic.load_calibration()
        os.makedirs("diagnostics", exist_ok=True)
        print("\nGenerating Lens Distortion Displacement Map...")
        plot_displacement_map(intrinsic)
    except Exception as e:
        print(f"[WARNING] Could not generate displacement map: {e}")

if __name__ == "__main__":
    compare()
