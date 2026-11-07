# Hole Metrology — High-Precision Optical Vision System

A desktop application for dimensional metrology of circular holes, cutouts, and workpiece features under backlit illumination. Designed specifically for thesis experiments:
1. **Super-Resolution (SR) Model Comparison:** Evaluate the impact of RAW, Bicubic, EDSR, SwinIR, HAN, NLSN, and Real-ESRGAN on measured physical diameters in millimeters versus nominal and tolerance (metrics: Bias, MAE, SD, MaxAE).
2. **Multi-Resolution Comparison:** Compare acquisition and measurement across 4K UHD (3840×2160), 2K QHD (2560×1440), 1080p FHD, and 720p HD.

---

## 🚀 Running the Application

Activate the conda environment with PySide6, OpenCV, and PyTorch installed:

```bash
conda activate tools
python main.py
```

Or run directly with the python executable:
```bash
C:\Users\NPC\miniconda3\envs\tools\python.exe main.py
```

---

## 📋 System Architecture & Pages

The application strictly contains **4 Dedicated Pages**:

### 1. `Live Inspection`
- **Interactive Camera Viewport:** Mouse-wheel zoom ($1\times$ to $50\times$), pan drag, double-click reset.
- **Prominent `INSPECT CURRENT FRAME` Button:** Executes full metrology pipeline on the live frame: undistorts with active profile, crops holes, runs selected SR model (RAW, Bicubic, or PyTorch weights), performs subpixel edge localization, transforms to physical coordinates via homography $H$, fits least-squares circle, and checks tolerances.
- **Always-Visible Model Selector:** Instant selection between RAW, Bicubic, and uploaded PyTorch models (EDSR, SwinIR, HAN, NLSN, Real-ESRGAN).
- **Upload / Manage Models:** Modal dialog to upload `.pt` PyTorch weights.
- **Live Result Table:** Nominal mm, Measured mm, Delta mm, Model, Resolution, Height, Pass/Fail Status.
- **Persistent Bottom Telemetry Bar:** Displays real-time metadata: Plate Name, Active Model, Calibration Profile & Scale ($mm/px$), Tolerance ($\pm 0.050\text{ mm}$), and Registered Hole Count.
- **Comparison History View:** Filter all historical runs across Plate, Resolution, Model, and Hole ID, with **Export Filtered CSV**.
- **Automatic Persistence:** Every run is automatically saved to JSON (`data/results/RUN_*.json`) and appended to `data/results/all_measurements.csv`.

### 2. `Register Plate`
- **Workpiece Feature Registration:** Capture reference frame from 4K stream or load image.
- **Automatic Plate Isolation:** Geometry & aspect-ratio scoring filter isolates the workpiece plate from surrounding table/backlight boundaries, preventing false-positive edge detections.
- **Blob Detection (OpenCV SimpleBlobDetector):** Polarity (Bright backlit / Dark toplit / Auto), Area thresholds.
- **Hole Naming & Nominal Assignment:** Click any hole on image to select, assign name and nominal diameter in mm (e.g. 7.796 mm, 14.637 mm).
- **Persistence:** Saved to `data/registrations/PLATE_<ID>/registration.json` with reference image.

### 3. `Calibration`
- **Profile-Based Calibration:** Profiles are saved per `(Working Height + Resolution)` combination (e.g., `25cm @ 3840x2160`, `30cm @ 2560x1440`).
- **Tab 1 - Intrinsic 3D:** ChArUco multi-view capture with diversity check, calibration RMS error calculation, K and D estimation, live undistorted stream preview.
- **Tab 2 - Planar Metric H:** Compute homography $H$, inlier ratio, Fit RMSE, 5-fold cross-validation RMSE, and scale (mm/px).
- **Digital Ruler:** Click any 2 points on the live stream to measure real-world physical distance in millimeters using the active profile.
- **Safety Check:** Clear warning if the user attempts to inspect with a height and resolution combination that lacks calibration.

### 4. `⚙ Camera & Focus Settings`
- **Dedicated Full-Page Optics Tuning:** Live camera feed with full real-time telemetry.
- **Real-Time Sharpness / Focus Variance:** Live Laplacian variance ($Var(\nabla^2 I)$) bar.
- **Dual Focus Modes:** Manual focus slider (0–750) and 1-click Software Auto-Focus Sweep.
- **Hardware Picture Controls:** Quick resolution switcher, exposure, brightness, contrast, and saturation adjustments with **Save Config** persistence.
