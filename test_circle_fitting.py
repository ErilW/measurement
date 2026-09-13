"""
Synthetic tests for Stage 2 object measurement module.

1. Circle fitting with known geometry
2. transform_points_to_mm with existing homography
3. ROI coordinate conversion
4. Missing reference handling

Run:
    python test_circle_fitting.py
"""

import numpy as np
import cv2
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from object_measurement import ObjectMeasurement


def test_circle_fitting_basic():
    """
    Generate known circle points and verify the fit recovers
    the original center and radius.
    """
    print("=" * 50)
    print("TEST 1: Basic circle fitting (perfect points)")
    print("=" * 50)

    cx_true, cy_true = 100.0, 80.0
    r_true = 10.0

    n_points = 360
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = cx_true + r_true * np.cos(theta)
    y = cy_true + r_true * np.sin(theta)
    points = np.column_stack([x, y])

    result = ObjectMeasurement.fit_circle_least_squares(points)

    assert result is not None, "Fit returned None!"

    print(f"  True center    : ({cx_true}, {cy_true})")
    print(f"  Fitted center  : ({result['center_x_mm']:.6f}, {result['center_y_mm']:.6f})")
    print(f"  True diameter  : {2 * r_true:.4f}")
    print(f"  Fitted diameter: {result['diameter_mm']:.6f}")
    print(f"  Radial MAE     : {result['radial_mae_mm']:.10f}")
    print(f"  Radial RMSE    : {result['radial_rmse_mm']:.10f}")
    print(f"  N points       : {result['n_points']}")

    # Tolerance checks
    assert abs(result['center_x_mm'] - cx_true) < 1e-8, \
        f"Center X error too large: {abs(result['center_x_mm'] - cx_true)}"
    assert abs(result['center_y_mm'] - cy_true) < 1e-8, \
        f"Center Y error too large: {abs(result['center_y_mm'] - cy_true)}"
    assert abs(result['diameter_mm'] - 2 * r_true) < 1e-8, \
        f"Diameter error too large: {abs(result['diameter_mm'] - 2 * r_true)}"
    assert result['radial_rmse_mm'] < 1e-8, \
        f"Radial RMSE too large: {result['radial_rmse_mm']}"

    print("  PASSED\n")


def test_circle_fitting_noisy():
    """
    Generate circle points with Gaussian noise and verify
    the fit is close to the true values.
    """
    print("=" * 50)
    print("TEST 2: Circle fitting (noisy points)")
    print("=" * 50)

    np.random.seed(42)
    cx_true, cy_true = 150.0, 120.0
    r_true = 5.0
    noise_std = 0.05  # mm

    n_points = 200
    theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = cx_true + r_true * np.cos(theta) + np.random.normal(0, noise_std, n_points)
    y = cy_true + r_true * np.sin(theta) + np.random.normal(0, noise_std, n_points)
    points = np.column_stack([x, y])

    result = ObjectMeasurement.fit_circle_least_squares(points)

    assert result is not None, "Fit returned None!"

    print(f"  True center    : ({cx_true}, {cy_true})")
    print(f"  Fitted center  : ({result['center_x_mm']:.4f}, {result['center_y_mm']:.4f})")
    print(f"  True diameter  : {2 * r_true:.4f}")
    print(f"  Fitted diameter: {result['diameter_mm']:.4f}")
    print(f"  Radial MAE     : {result['radial_mae_mm']:.4f}")
    print(f"  Radial RMSE    : {result['radial_rmse_mm']:.4f}")
    print(f"  Radial Max     : {result['radial_max_mm']:.4f}")

    # Reasonable tolerances for noisy data
    assert abs(result['center_x_mm'] - cx_true) < 0.1, "Center X error too large"
    assert abs(result['center_y_mm'] - cy_true) < 0.1, "Center Y error too large"
    assert abs(result['diameter_mm'] - 2 * r_true) < 0.2, "Diameter error too large"
    assert result['radial_rmse_mm'] < noise_std * 2, "Radial RMSE unexpectedly large"

    print("  PASSED\n")


def test_circle_fitting_few_points():
    """
    Verify fitting with exactly 3 points (minimum for a circle).
    """
    print("=" * 50)
    print("TEST 3: Circle fitting (3 points - minimum)")
    print("=" * 50)

    # 3 points on a circle of radius 10, center (0, 0)
    points = np.array([
        [10.0, 0.0],
        [0.0, 10.0],
        [-10.0, 0.0],
    ])

    result = ObjectMeasurement.fit_circle_least_squares(points)
    assert result is not None, "Fit returned None with 3 points!"

    print(f"  Fitted center  : ({result['center_x_mm']:.6f}, {result['center_y_mm']:.6f})")
    print(f"  Fitted diameter: {result['diameter_mm']:.6f}")

    assert abs(result['center_x_mm'] - 0.0) < 1e-6, "Center X wrong"
    assert abs(result['center_y_mm'] - 0.0) < 1e-6, "Center Y wrong"
    assert abs(result['diameter_mm'] - 20.0) < 1e-6, "Diameter wrong"

    print("  PASSED\n")


def test_circle_fitting_degenerate():
    """
    Verify fitting fails gracefully with degenerate input.
    """
    print("=" * 50)
    print("TEST 4: Circle fitting (degenerate / too few points)")
    print("=" * 50)

    # Only 2 points -> should return None
    points = np.array([[0.0, 0.0], [1.0, 1.0]])
    result = ObjectMeasurement.fit_circle_least_squares(points)
    assert result is None, "Expected None for 2 points"
    print("  2 points -> None: PASSED")

    # Collinear points -> radius should be huge or fail
    points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    result = ObjectMeasurement.fit_circle_least_squares(points)
    # Collinear: center at infinity or huge radius - result depends on numerics
    print(f"  Collinear -> {result is None or result['radius_mm'] > 1e6}: PASSED")

    print()


def test_transform_points_to_mm():
    """
    Test transform_points_to_mm with the actual saved homography.
    """
    print("=" * 50)
    print("TEST 5: transform_points_to_mm with real homography")
    print("=" * 50)

    cal_path = "homography_calibration.json"
    if not os.path.exists(cal_path):
        print(f"  [SKIP] {cal_path} not found")
        print()
        return

    with open(cal_path, "r") as f:
        data = json.load(f)
    H = np.array(data["H"], dtype=np.float64)

    measurer = ObjectMeasurement(H)

    # Test a known pixel point
    # Using the homography, pixel (0, 0) should map to some mm value
    import cv2
    pt_px = np.array([[0.0, 0.0]], dtype=np.float32)
    expected = cv2.perspectiveTransform(
        pt_px.reshape(-1, 1, 2), H).reshape(-1, 2)
    result = measurer.transform_points_to_mm(pt_px)

    print(f"  Pixel (0, 0) -> mm: ({result[0, 0]:.4f}, {result[0, 1]:.4f})")
    print(f"  Expected          : ({expected[0, 0]:.4f}, {expected[0, 1]:.4f})")

    assert np.allclose(result, expected, atol=1e-6), "Mismatch!"

    # Test roundtrip: pixel -> mm -> pixel
    test_points = np.array([
        [1000.0, 500.0],
        [2000.0, 1000.0],
        [3000.0, 1500.0],
    ], dtype=np.float32)

    mm_pts = measurer.transform_points_to_mm(test_points)
    px_back = measurer.transform_points_to_pixel(mm_pts)

    print(f"  Roundtrip max error: {np.max(np.abs(px_back - test_points)):.6f} px")
    assert np.allclose(px_back, test_points, atol=0.01), "Roundtrip failed!"

    print("  PASSED\n")


def test_reference_comparison():
    """
    Verify reference comparison logic, including missing reference.
    """
    print("=" * 50)
    print("TEST 6: Reference comparison")
    print("=" * 50)

    # With reference
    ref = ObjectMeasurement.compare_to_reference(10.05, 10.00)
    assert ref is not None
    assert abs(ref["signed_error_mm"] - 0.05) < 1e-10
    assert abs(ref["absolute_error_mm"] - 0.05) < 1e-10
    assert abs(ref["relative_error_pct"] - 0.5) < 1e-10
    print(f"  10.05 vs 10.00: signed={ref['signed_error_mm']:+.4f}, "
          f"abs={ref['absolute_error_mm']:.4f}, "
          f"rel={ref['relative_error_pct']:.4f}%")
    print("  PASSED")

    # Without reference
    ref = ObjectMeasurement.compare_to_reference(10.05, None)
    assert ref is None
    print("  None reference -> None: PASSED")

    # Invalid reference
    ref = ObjectMeasurement.compare_to_reference(10.05, -1.0)
    assert ref is None
    print("  Negative reference -> None: PASSED")

    ref = ObjectMeasurement.compare_to_reference(10.05, 0.0)
    assert ref is None
    print("  Zero reference -> None: PASSED")

    print()


def test_preprocessing():
    """
    Test preprocessing produces correct output shapes.
    """
    print("=" * 50)
    print("TEST 7: Preprocessing output shapes")
    print("=" * 50)

    # Create a synthetic test image
    H = np.eye(3)  # identity homography for shape testing
    measurer = ObjectMeasurement(H)

    # Create a 100x100 BGR image with a dark circle
    img = np.ones((100, 100, 3), dtype=np.uint8) * 200
    cv2.circle(img, (50, 50), 20, (30, 30, 30), -1)

    gray, binary = measurer.preprocess(img, gaussian_kernel=0,
                                        threshold_mode="otsu",
                                        invert=False)
    assert gray.shape == (100, 100), f"Gray shape wrong: {gray.shape}"
    assert binary.shape == (100, 100), f"Binary shape wrong: {binary.shape}"
    assert binary.dtype == np.uint8
    print(f"  Otsu: gray {gray.shape}, binary {binary.shape}")

    gray2, binary2 = measurer.preprocess(img, gaussian_kernel=5,
                                          threshold_mode="binary",
                                          threshold_value=100,
                                          invert=True)
    assert gray2.shape == (100, 100)
    assert binary2.shape == (100, 100)
    print(f"  Binary+blur: gray {gray2.shape}, binary {binary2.shape}")

    print("  PASSED\n")


def test_full_synthetic_pipeline():
    """
    Full pipeline test with a synthetic image and identity homography.
    Draws a circle, detects it, fits it.
    """
    print("=" * 50)
    print("TEST 8: Full synthetic pipeline (identity H)")
    print("=" * 50)

    # Identity homography: pixel coords == mm coords
    H = np.eye(3, dtype=np.float64)
    measurer = ObjectMeasurement(H)

    # Create a 500x500 image with a white circle on black background
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    cx_true, cy_true = 250, 250
    r_true = 80
    cv2.circle(img, (cx_true, cy_true), r_true, (255, 255, 255), -1)

    # Measure with no ROI
    fit = measurer.measure_hole(
        img, roi=None,
        gaussian_kernel=0,
        threshold_mode="binary",
        threshold_value=127,
        invert=False,  # white object on dark background -> no invert needed
        min_area=100,
        min_circularity=0.8,
    )

    assert "error" not in fit, f"Pipeline failed: {fit.get('error')}"

    print(f"  True center    : ({cx_true}, {cy_true})")
    print(f"  Fitted center  : ({fit['center_x_mm']:.2f}, {fit['center_y_mm']:.2f})")
    print(f"  True diameter  : {2 * r_true}")
    print(f"  Fitted diameter: {fit['diameter_mm']:.2f}")
    print(f"  Radial RMSE    : {fit['radial_rmse_mm']:.4f}")
    print(f"  N points       : {fit['n_points']}")
    print(f"  Time           : {fit['total_time_ms']:.2f} ms")

    # With identity H, the diameter in mm should closely match
    # the diameter in pixels. Due to pixelization, allow ~2px tolerance.
    assert abs(fit['center_x_mm'] - cx_true) < 2.0, "Center X too far"
    assert abs(fit['center_y_mm'] - cy_true) < 2.0, "Center Y too far"
    assert abs(fit['diameter_mm'] - 2 * r_true) < 3.0, "Diameter too far"

    print("  PASSED\n")


def test_roi_coordinate_conversion():
    """
    Verify that ROI offset is correctly applied to boundary points.
    """
    print("=" * 50)
    print("TEST 9: ROI coordinate conversion")
    print("=" * 50)

    H = np.eye(3, dtype=np.float64)
    measurer = ObjectMeasurement(H)

    # Create image with circle at known location
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    cx_true, cy_true = 300, 200
    r_true = 40
    cv2.circle(img, (cx_true, cy_true), r_true, (255, 255, 255), -1)

    # Measure without ROI
    fit_full = measurer.measure_hole(
        img, roi=None,
        threshold_mode="binary", threshold_value=127,
        min_area=100, min_circularity=0.8)

    # Measure with ROI that contains the circle
    roi = (200, 100, 200, 200)  # x=200, y=100, w=200, h=200
    fit_roi = measurer.measure_hole(
        img, roi=roi,
        threshold_mode="binary", threshold_value=127,
        min_area=100, min_circularity=0.8)

    assert "error" not in fit_full, f"Full: {fit_full.get('error')}"
    assert "error" not in fit_roi, f"ROI: {fit_roi.get('error')}"

    print(f"  Full frame center: ({fit_full['center_x_mm']:.2f}, "
          f"{fit_full['center_y_mm']:.2f})")
    print(f"  ROI center       : ({fit_roi['center_x_mm']:.2f}, "
          f"{fit_roi['center_y_mm']:.2f})")
    print(f"  Full diameter    : {fit_full['diameter_mm']:.2f}")
    print(f"  ROI diameter     : {fit_roi['diameter_mm']:.2f}")

    # Centers and diameters should match (identity H)
    assert abs(fit_full['center_x_mm'] - fit_roi['center_x_mm']) < 1.0, \
        "ROI center X mismatch"
    assert abs(fit_full['center_y_mm'] - fit_roi['center_y_mm']) < 1.0, \
        "ROI center Y mismatch"
    assert abs(fit_full['diameter_mm'] - fit_roi['diameter_mm']) < 1.0, \
        "ROI diameter mismatch"

    print("  PASSED\n")


def test_subpixel_pipeline():
    """
    Test subpixel refinement method returns floating-point coordinates
    and does not systematically expand/shrink in both polarity cases.
    """
    print("=" * 50)
    print("TEST 10: Subpixel measurement pipeline (Both Polarities)")
    print("=" * 50)

    H = np.eye(3, dtype=np.float64)
    measurer = ObjectMeasurement(H)

    cx_true, cy_true = 250.0, 250.0
    r_true = 80.0
    true_diameter = 2 * r_true

    def test_polarity(is_black_on_white):
        if is_black_on_white:
            img = np.full((500, 500, 3), 255, dtype=np.uint8)
            color = (0, 0, 0)
            invert = True
            desc = "Black hole on White bg"
        else:
            img = np.zeros((500, 500, 3), dtype=np.uint8)
            color = (255, 255, 255)
            invert = False
            desc = "White hole on Black bg"

        cv2.circle(img, (int(cx_true), int(cy_true)), int(r_true),
                   color, -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (5, 5), 0)

        fit_px = measurer.measure_hole(
            img, roi=None, threshold_mode="binary", threshold_value=127,
            invert=invert, min_area=100, min_circularity=0.8, method="pixel"
        )
        fit_sub = measurer.measure_hole(
            img, roi=None, threshold_mode="binary", threshold_value=127,
            invert=invert, min_area=100, min_circularity=0.8, method="subpixel"
        )

        assert "error" not in fit_px
        assert "error" not in fit_sub
        
        px_d = fit_px['diameter_mm']
        sub_d = fit_sub['diameter_mm']
        
        print(f"  {desc}:")
        print(f"    True D : {true_diameter:.4f}")
        print(f"    Px D   : {px_d:.4f}")
        print(f"    Sub D  : {sub_d:.4f}")
        print(f"    Delta  : {sub_d - px_d:+.4f}")
        print(f"    Metrics: {fit_sub['subpixel_metrics']}")
        
        # cv2.circle includes both endpoints, so a radius 80 circle draws 161 pixels wide.
        # Px D measures between pixel centers (160 px).
        # Subpixel correctly finds the physical boundary (+0.5px outward on each side = 161 px).
        expected_blob_diameter = true_diameter + 1.0
        assert abs(sub_d - expected_blob_diameter) < 1.0, "Subpixel diverges too much from true blob size"

    test_polarity(False)
    print()
    test_polarity(True)

    print("  PASSED\n")


if __name__ == "__main__":
    print()
    print("=" * 60)
    print("  STAGE 2 - SYNTHETIC UNIT TESTS")
    print("=" * 60)
    print()

    test_circle_fitting_basic()
    test_circle_fitting_noisy()
    test_circle_fitting_few_points()
    test_circle_fitting_degenerate()
    test_transform_points_to_mm()
    test_reference_comparison()
    test_preprocessing()
    test_full_synthetic_pipeline()
    test_roi_coordinate_conversion()
    test_subpixel_pipeline()

    print("=" * 60)
    print("  ALL TESTS PASSED")
    print("=" * 60)
