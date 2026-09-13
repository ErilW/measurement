import re

with open('test_object_measurement.py', 'r') as f:
    content = f.read()

# We need to replace the entire run_repeated_measurement function.
# It starts at `def run_repeated_measurement(` and ends before `# ======================================================================\n# Live camera mode`.

new_func = '''def run_repeated_measurement(measurer, get_frame_fn, rois, args,
                             reference_mm=None, flush_count=3,
                             min_interval_ms=100):
    """
    Collect N successful measurements for all ROIs and log to CSV.
    """
    n_samples = args.samples
    n_holes = len(rois)
    all_records = {i: [] for i in range(n_holes)}  # per-hole records
    frame_idx = 0
    attempt = 0
    max_attempts = n_samples * 10
    
    is_compare = (args.method == "compare")

    print()
    print("=" * 50)
    print(f"REPEATED MEASUREMENT: {n_holes} hole(s), {n_samples} samples ...")
    print(f"  Mode           : {args.method}")
    print(f"  Buffer flush   : {flush_count} frames")
    print(f"  Min interval   : {min_interval_ms} ms")
    print("=" * 50)

    last_acquire_time = 0.0
    completed_samples = 0

    while completed_samples < n_samples and attempt < max_attempts:
        attempt += 1

        now = time.perf_counter()
        elapsed_ms = (now - last_acquire_time) * 1000.0
        if elapsed_ms < min_interval_ms:
            time.sleep((min_interval_ms - elapsed_ms) / 1000.0)

        for _ in range(flush_count):
            get_frame_fn()

        last_acquire_time = time.perf_counter()
        acquire_ts = datetime.now().isoformat()
        ok, frame = get_frame_fn()
        if not ok:
            print(f"  Frame grab failed (attempt {attempt})")
            continue

        frame_idx += 1
        all_ok = True
        frame_fits = []

        for hi, roi in enumerate(rois):
            if is_compare:
                fit_px = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method="pixel",
                )
                fit_sub = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method="subpixel",
                )
                if "error" in fit_px or "error" in fit_sub:
                    print(f"  Frame {frame_idx} Hole {hi+1}: FAILED")
                    all_ok = False
                    break
                frame_fits.append((hi, fit_px, fit_sub))
            else:
                fit = measurer.measure_hole(
                    frame, roi=roi,
                    gaussian_kernel=args.gaussian_kernel,
                    threshold_mode=args.threshold_mode,
                    threshold_value=args.threshold_value,
                    invert=args.invert,
                    min_area=args.min_area,
                    max_area=args.max_area if args.max_area > 0 else None,
                    min_circularity=args.min_circularity,
                    method=args.method,
                )
                if "error" in fit:
                    print(f"  Frame {frame_idx} Hole {hi+1}: FAILED - {fit['error']}")
                    all_ok = False
                    break
                frame_fits.append((hi, fit, None))

        if not all_ok:
            continue

        # Record all holes for this frame
        for fit_tuple in frame_fits:
            if is_compare:
                hi, fit_px, fit_sub = fit_tuple
                delta = fit_sub["diameter_mm"] - fit_px["diameter_mm"]
                rec = {
                    "sample_index": completed_samples + 1,
                    "hole_index": hi + 1,
                    "acquisition_timestamp": acquire_ts,
                    "frame_index": frame_idx,
                    "pixel_diameter_mm": fit_px["diameter_mm"],
                    "subpixel_diameter_mm": fit_sub["diameter_mm"],
                    "delta_diameter_mm": delta,
                    "pixel_radial_rmse_mm": fit_px["radial_rmse_mm"],
                    "subpixel_radial_rmse_mm": fit_sub["radial_rmse_mm"],
                    "pixel_processing_ms": fit_px["total_time_ms"],
                    "subpixel_processing_ms": fit_sub["total_time_ms"],
                }
            else:
                hi, fit, _ = fit_tuple
                rec = {
                    "sample_index": completed_samples + 1,
                    "hole_index": hi + 1,
                    "method": fit.get("method", "pixel"),
                    "acquisition_timestamp": acquire_ts,
                    "frame_index": frame_idx,
                    "diameter_mm": fit["diameter_mm"],
                    "center_x_mm": fit["center_x_mm"],
                    "center_y_mm": fit["center_y_mm"],
                    "radius_mm": fit["radius_mm"],
                    "radial_mae_mm": fit["radial_mae_mm"],
                    "radial_rmse_mm": fit["radial_rmse_mm"],
                    "radial_max_mm": fit["radial_max_mm"],
                    "n_points": fit["n_points"],
                    "processing_time_ms": fit["total_time_ms"],
                }
                if reference_mm is not None and reference_mm > 0:
                    ref = measurer.compare_to_reference(fit["diameter_mm"], reference_mm)
                    rec["signed_error_mm"] = ref["signed_error_mm"]
                    rec["absolute_error_mm"] = ref["absolute_error_mm"]
            all_records[hi].append(rec)

        completed_samples += 1
        if is_compare:
            parts = "  ".join(f"H{hi+1}(d={fit_sub['diameter_mm']-fit_px['diameter_mm']:.4f})" for hi, fit_px, fit_sub in frame_fits)
        else:
            parts = "  ".join(f"H{hi+1}={fit['diameter_mm']:.4f}" for hi, fit, _ in frame_fits)
        print(f"  Sample {completed_samples:3d}/{n_samples}: {parts}")

    if completed_samples == 0:
        print("[ERROR] No successful measurements collected.")
        return

    # Statistics per hole
    for hi in range(n_holes):
        records = all_records[hi]
        if not records:
            continue
        
        print()
        print("=" * 50)
        print(f"REPEATABILITY SUMMARY - Hole {hi+1}")
        print("=" * 50)
        print(f"  Successful samples  : {len(records)} / {n_samples}")
        
        if is_compare:
            px_diam = np.array([r["pixel_diameter_mm"] for r in records])
            sub_diam = np.array([r["subpixel_diameter_mm"] for r in records])
            delta = np.array([r["delta_diameter_mm"] for r in records])
            
            print()
            print("Pixel:")
            print(f"  Mean diameter       : {np.mean(px_diam):.4f} mm")
            print(f"  Std deviation       : {np.std(px_diam, ddof=1) if len(px_diam)>1 else 0:.4f} mm")
            print(f"  Min/Max/Range       : {np.min(px_diam):.4f} / {np.max(px_diam):.4f} / {np.ptp(px_diam):.4f} mm")
            
            print()
            print("Subpixel:")
            print(f"  Mean diameter       : {np.mean(sub_diam):.4f} mm")
            print(f"  Std deviation       : {np.std(sub_diam, ddof=1) if len(sub_diam)>1 else 0:.4f} mm")
            print(f"  Min/Max/Range       : {np.min(sub_diam):.4f} / {np.max(sub_diam):.4f} / {np.ptp(sub_diam):.4f} mm")
            
            print()
            print("Comparison (Subpixel - Pixel):")
            print(f"  Mean delta          : {np.mean(delta):.4f} mm")
            print(f"  Std deviation delta : {np.std(delta, ddof=1) if len(delta)>1 else 0:.4f} mm")
            print(f"  Min/Max delta       : {np.min(delta):.4f} / {np.max(delta):.4f} mm")
            
        else:
            diameters = np.array([r["diameter_mm"] for r in records])
            times = np.array([r["processing_time_ms"] for r in records])

            print(f"  Mean diameter       : {np.mean(diameters):.4f} mm")
            print(f"  Std deviation       : {np.std(diameters, ddof=1) if len(diameters)>1 else 0:.4f} mm")
            print(f"  Min                 : {np.min(diameters):.4f} mm")
            print(f"  Max                 : {np.max(diameters):.4f} mm")
            print(f"  Range               : {np.ptp(diameters):.4f} mm")

            if reference_mm is not None and reference_mm > 0:
                signed = np.array([r["signed_error_mm"] for r in records])
                absolute = np.array([r["absolute_error_mm"] for r in records])
                print()
                print(f"  Reference           : {reference_mm:.4f} mm")
                print(f"  Mean bias           : {np.mean(signed):+.4f} mm")
                print(f"  MAE                 : {np.mean(absolute):.4f} mm")
                print(f"  RMSE                : {np.sqrt(np.mean(signed**2)):.4f} mm")

            print()
            print(f"  Mean proc time      : {np.mean(times):.2f} ms")

    # Save CSV
    os.makedirs("results", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = f"results/hole_baseline_{ts}.csv"

    flat_records = []
    for hi in range(n_holes):
        flat_records.extend(all_records[hi])
    flat_records.sort(key=lambda r: (r["sample_index"], r["hole_index"]))

    if flat_records:
        fieldnames = list(flat_records[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flat_records)

    # Save companion metadata JSON
    meta_path = csv_path.replace(".csv", "_meta.json")
    meta = {
        "experiment": f"hole_baseline_{args.method}",
        "timestamp": ts,
        "camera_resolution": [args.frame_w, args.frame_h] if hasattr(args, "frame_w") else None,
        "method": args.method,
        "calibration_file": args.calibration,
        "threshold_mode": args.threshold_mode,
        "threshold_value": args.threshold_value,
        "invert": args.invert,
        "gaussian_kernel": args.gaussian_kernel,
        "min_area": args.min_area,
        "max_area": args.max_area,
        "min_circularity": args.min_circularity,
        "rois": [list(r) for r in rois],
        "n_holes": n_holes,
        "reference_mm": reference_mm,
        "n_samples_requested": n_samples,
        "n_samples_collected": completed_samples,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)

    print()
    print(f"CSV saved  : {csv_path}")
    print(f"Meta saved : {meta_path}")'''

pattern = re.compile(r'def run_repeated_measurement.*?# Live camera mode', re.DOTALL)

# Insert the replacement block keeping the # Live camera mode part
new_content = pattern.sub(new_func + '\n\n\n# ======================================================================\n# Live camera mode', content)

with open('test_object_measurement.py', 'w') as f:
    f.write(new_content)
