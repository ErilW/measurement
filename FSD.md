# Functional Specification Document (FSD)
## High-Precision Hole Metrology & Vision Inspection System

**Document Version:** 1.0  
**Status:** Approved / Baseline Architecture  
**System Base:** PySide6, OpenCV 4.10, DirectShow 4K YUY2, Subpixel Optical Metrology  
**Workspace:** `C:\Users\NPC\Documents\skripsi`  
**Associated UI Design:** `C:\Users\NPC\Documents\skripsi\ui_design.figcraft`  

---

## 1. Executive Summary & System Purpose

The **Hole Metrology System** is a high-precision computer vision metrology application designed for non-contact dimensional inspection of machined holes, cutouts, and workpiece features. Built upon a 4K optical setup (3840×2160 native resolution), the system combines **3D lens intrinsic distortion calibration ($K, D$)**, **planar homography mapping ($H$)**, **automated blob extraction**, and **least-squares subpixel circle fitting** to achieve dimensional measurement accuracy benchmarked directly against industrial Video Measuring Systems (VMS).

```mermaid
flowchart LR
    A["4K USB Camera\n(DirectShow YUY2)"] --> B["Acquisition Thread\n(QThread / 25 Hz)"]
    B --> C{"Operating Mode"}
    C -->|Intrinsic Mode| D["ChArUco 3D Calibration\n(K, D Matrices)"]
    C -->|Planar Mode| E["Metric Homography\n(H Matrix mm/px)"]
    C -->|Registration| F["Blob Detection\n(SimpleBlobDetector)"]
    C -->|Live Inspection| G["Subpixel Metrology &\nNominal Tracking"]
```

---

## 2. Feature Matrix: "For Me" (Researcher/Developer) vs. "For the User" (Operator/Inspector)

A clear boundary is maintained between **research/developer engineering capabilities** (for system validation, calibration, algorithm tuning, and thesis experimentation) and **end-user operational capabilities** (for daily inspection, plate loading, and pass/fail verification).

| Subsystem / Capability | 🔬 For Me (Researcher / Engineer) | 👤 For the User (Operator / Inspector) |
| :--- | :--- | :--- |
| **Camera Hardware Control** | • Raw DirectShow backend configuration.<br>• Laplacian variance sharpness curve sweep algorithm (`_execute_software_autofocus`).<br>• Exposure/saturation/contrast tuning to balance backlit edge contrast.<br>• JSON config persistence (`camera_config.json`). | • 1-click **Start / Stop Camera** button.<br>• Quick Target Resolution dropdown (4K, 2K, 1080p, 720p).<br>• Color-coded hardware status badge (`CAMERA LIVE` vs `DISCONNECTED`).<br>• 1-click "⚡ Auto Focus (Software Search)" button. |
| **Optical Distortion Calibration** | • Multi-view ChArUco corner collection with angular/spatial diversity verification.<br>• Calculation of intrinsic matrix $K$ and radial/tangential distortion parameters $D = [k_1, k_2, p_1, p_2, k_3]$.<br>• Generation of coverage diagnostic scatter plots (`intrinsic_calibration_coverage.png`).<br>• RMS reprojection error evaluation (< 0.2 px target). | • Visual real-time corner crosshairs and corner count HUD.<br>• "Show Undistorted Live Stream" toggle for visual distortion removal.<br>• Simple 1-click "⚡ Calibrate & Save Intrinsics". |
| **Planar Metric Calibration ($H$)** | • Planar homography matrix $H$ mapping $(u, v) \rightarrow (X, Y)\text{ mm}$.<br>• RANSAC corner outlier filtering and inlier ratio monitoring.<br>• Cross-validation RMSE and mean Euclidean error estimation.<br>• Local metric scale validation ($\approx 0.1197\text{ mm/px}$, density $\approx 8.35\text{ px/mm}$). | • 1-click "📐 Compute Planar Homography".<br>• Interactive 2-click digital ruler tool: click two points on canvas to instantly display physical distance in mm. |
| **Plate Feature Registration** | • SimpleBlobDetector parameter optimization (polarity, area thresholds without rigid circularity filter).<br>• Sub-contour hierarchy parsing and polygon simplification ($N \le 150$ vertices).<br>• UUID plate namespace serialization (`PLATE_<UUID>/registration.json`). | • 1-click "📸 Capture Reference" from camera or "📁 Load Image".<br>• 1-click "🔍 Detect Blobs".<br>• Click directly on any blob in the image canvas to select and rename.<br>• Save registration profile for repeated use. |
| **Live Part Inspection** | • Quantitative comparison vs VMS reference data ($7.796\text{ mm}$ small hole, $14.637\text{ mm}$ large hole).<br>• Repeatability std analysis ($0.0036\text{ mm}$ small, $0.0023\text{ mm}$ large).<br>• Pixel contour vs subpixel edge profile analysis. | • Load registered plate JSON with 1-click.<br>• Interactive Zoom & Pan (1x to 50x zoom, drag to pan, double-click to reset).<br>• Real-time feature checklist table with nominal coordinates and detection status. |

---

## 3. UI Design Architecture & Screens

The user interface is structured as a single-window desktop application with top-level controls, an expandable hardware drawer, navigation tabs, and a dual-pane workspace.

````carousel
![All Screens Overview](all_screens_overview.png)
<!-- slide -->
![Screen 1 - Live Inspection](screen_live_inspection.png)
<!-- slide -->
![Screen 2 - Plate Feature Registration](screen_register_plate.png)
<!-- slide -->
![Screen 3 - Calibration](screen_calibration.png)
````

### 3.1. Screen 1: Live Inspection & Hardware Drawer
- **Header:** System branding, Quick Resolution dropdown, `⚙ Camera Settings` toggle, `Start/Stop Camera`, live connection badge (`CAMERA LIVE 3840x2160`), and application exit.
- **Camera Settings Drawer (Collapsible):**
  - **Acquisition:** Device index selection (0–10), resolution presets.
  - **Focus Controls:** Hardware auto-focus toggle, manual focus slider (0–750), software sharpness auto-focus sweep button with live status readout.
  - **Picture Adjustments:** Sliders for brightness, contrast, saturation, exposure, and hardware zoom.
  - **Persistence:** `Save Configuration` and `Reload Config`.
- **Dual-Pane Body:**
  - **Left (70%):** Interactive Camera Viewport with custom pan/zoom renderer (1x–50x), live frame overlay, and secondary camera toggle controls.
  - **Right (30%):** Workpiece inspection panel with `Load Registration JSON`, plate metadata summary, and nominal coordinate tracking table.

### 3.2. Screen 2: Workpiece Feature Registration (`RegisterPage`)
- **Left (70%):** Viewport displaying reference image with detected blobs highlighted in green outlines and the selected blob in yellow/cyan glow with crosshairs. Bottom actions: `📸 Capture Reference`, `📁 Load Image`, `🔍 Detect Blobs`.
- **Right (30%):**
  - **Plate Identifier:** Text field for workpiece name/batch serial.
  - **Detection Parameters:** Polarity dropdown (Bright backlit / Dark toplit / Auto), Min Area spinbox, Max Area spinbox.
  - **Blob Data Table:** Displays Blob ID, Center $(X, Y)$, Pixel Diameter, and Area $(\text{px}^2)$.
  - **Interactive Editing:** Click-on-canvas selection, custom name text box with `Assign Name`, `🗑 Delete Selected`, `🧹 Clear All`, and `💾 Save Registration JSON`.

### 3.3. Screen 3: 3D & Planar Calibration (`CalibrationPage`)
- **Left (70%):** Live calibration viewport with ChArUco corner detection HUD, diversity validation messages ("READY TO CAPTURE" vs "Duplicate View"), and dynamic two-point digital measurement ruler with distance tag.
- **Right (30%):**
  - **ChArUco Setup:** Board parameters (Square size mm, Marker size mm, Pattern columns & rows).
  - **Tab 1 - Intrinsic (3D):** Undistorted preview checkbox, multi-view capture counter, `Calibrate & Save Intrinsics`, and RMS reprojection metrics.
  - **Tab 2 - Planar Metric (H):** Planar homography computation button, inlier count, Fit RMSE, Cross-Validation RMSE, and measurement ruler clear button.

---

## 4. Software Architecture & Implementation Details

```mermaid
graph TD
    subgraph UI ["User Interface Layer (PySide6)"]
        MW["MainWindow"]
        SB["CameraSettingsBar (Drawer)"]
        LP["LivePage"]
        RP["RegisterPage"]
        CP["CalibrationPage"]
        CV["CameraView (InteractiveViewport)"]
    end

    subgraph Controller ["Application Control"]
        AC["AppController"]
    end

    subgraph Workers ["Threading Layer"]
        CW["CameraWorker (QThread)"]
    end

    subgraph Core ["Vision & Metrology Algorithms"]
        CALIB_3D["IntrinsicCalibration\n(camera_intrinsic_calibration.py)"]
        CALIB_2D["PlanarCalibration\n(planar_calibration.py)"]
        MEASURE["ObjectMeasurement\n(object_measurement.py)"]
    end

    MW --> AC
    MW --> SB
    MW --> LP
    MW --> RP
    MW --> CP
    LP --> CV
    RP --> CV
    CP --> CV
    AC --> CW
    CP --> CALIB_3D
    CP --> CALIB_2D
    LP --> MEASURE
```

### 4.1. Core Modules

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `main.py` | Application entry point, Windows SIGINT signal timer, graceful shutdown hook. | `main()` |
| [ui/main_window.py](file:///c:/Users/NPC/Documents/skripsi/ui/main_window.py) | Main window layout, header bar, navigation router, stylesheet theme, status polling timer. | `MainWindow` |
| [ui/app_controller.py](file:///c:/Users/NPC/Documents/skripsi/ui/app_controller.py) | Central state coordinator, camera thread supervisor, signal routing. | `AppController` |
| [ui/workers/camera_worker.py](file:///c:/Users/NPC/Documents/skripsi/ui/workers/camera_worker.py) | Dedicated QThread for DirectShow YUY2 capture, frame throttling (25 Hz), software AF sweep. | `CameraWorker` |
| [ui/widgets/camera_view.py](file:///c:/Users/NPC/Documents/skripsi/ui/widgets/camera_view.py) | QPainter interactive viewport supporting smooth wheel zoom (1x-50x), dragging pan, coordinate transform. | `CameraView`, `InteractiveViewport` |
| [ui/widgets/camera_settings_bar.py](file:///c:/Users/NPC/Documents/skripsi/ui/widgets/camera_settings_bar.py) | Drawer widget with resolution selector, focus sliders, picture adjustments. | `CameraSettingsBar` |
| [ui/pages/live_page.py](file:///c:/Users/NPC/Documents/skripsi/ui/pages/live_page.py) | Live inspection screen, registration JSON loader, nominal coordinate tracking table. | `LivePage` |
| [ui/pages/register_page.py](file:///c:/Users/NPC/Documents/skripsi/ui/pages/register_page.py) | Workpiece registration screen, SimpleBlobDetector runner, interactive naming, JSON storage. | `RegisterPage` |
| [ui/pages/calibration_page.py](file:///c:/Users/NPC/Documents/skripsi/ui/pages/calibration_page.py) | Intrinsic distortion calibration, planar homography computation, digital ruler tool. | `CalibrationPage` |
| [camera_intrinsic_calibration.py](file:///c:/Users/NPC/Documents/skripsi/camera_intrinsic_calibration.py) | 3D ChArUco corner detection, view diversity checker, calibration math, image undistortion. | `IntrinsicCalibration` |
| [planar_calibration.py](file:///c:/Users/NPC/Documents/skripsi/planar_calibration.py) | Planar metric homography estimation, RANSAC, cross-validation, physical distance measurement. | `PlanarCalibration` |
| [object_measurement.py](file:///c:/Users/NPC/Documents/skripsi/object_measurement.py) | Metrology pipeline: contour extraction, homography transformation, least-squares circle fitting. | `ObjectMeasurement` |

---

## 5. Mathematical & Metrology Formulations

### 5.1. Intrinsic Lens Distortion Model
A 3D point in world coordinates is projected to distorted sensor pixel coordinates $[u_d, v_d]^T$ via:

$$\begin{bmatrix} x_n \\ y_n \end{bmatrix} = \begin{bmatrix} X_c / Z_c \\ Y_c / Z_c \end{bmatrix}$$

$$r^2 = x_n^2 + y_n^2$$

$$\begin{bmatrix} x_{\text{dist}} \\ y_{\text{dist}} \end{bmatrix} = (1 + k_1 r^2 + k_2 r^4 + k_3 r^6) \begin{bmatrix} x_n \\ y_n \end{bmatrix} + \begin{bmatrix} 2 p_1 x_n y_n + p_2 (r^2 + 2 x_n^2) \\ p_1 (r^2 + 2 y_n^2) + 2 p_2 x_n y_n \end{bmatrix}$$

$$\begin{bmatrix} u_d \\ v_d \\ 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} x_{\text{dist}} \\ y_{\text{dist}} \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_{\text{dist}} \\ y_{\text{dist}} \\ 1 \end{bmatrix}$$

Undistortion transforms $[u_d, v_d]^T \rightarrow [u, v]^T$, mapping real-world straight lines back to collinear pixel arrays.

### 5.2. Planar Metric Homography ($H$)
Assuming workpiece features lie on a single planar surface ($Z=0$), the transformation between undistorted sensor pixels $[u, v, 1]^T$ and physical world millimeters $[X, Y, 1]^T$ is linear in projective coordinates:

$$s \begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} = \mathbf{H} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

Physical metric coordinates:

$$X = \frac{h_{11} u + h_{12} v + h_{13}}{h_{31} u + h_{32} v + h_{33}}, \quad Y = \frac{h_{21} u + h_{22} v + h_{23}}{h_{31} u + h_{32} v + h_{33}}$$

### 5.3. Least-Squares Circle Fitting
Given $N$ physical contour boundary points $(X_i, Y_i)_{i=1}^N$ in millimeters, the circle parameters $(X_c, Y_c, R)$ are determined by minimizing the algebraic error:

$$\min_{A, B, C} \sum_{i=1}^N \left( X_i^2 + Y_i^2 + A X_i + B Y_i + C \right)^2$$

Center and diameter are solved via linear least squares:

$$X_c = -\frac{A}{2}, \quad Y_c = -\frac{B}{2}, \quad R = \sqrt{\frac{A^2 + B^2}{4} - C}, \quad \text{Diameter} = 2R$$

---

## 6. Experimental Performance Summary (vs VMS Benchmark)

The system's optical and sampling configuration yields the following validated performance:

| Benchmark Metric | Setup Lama (~60 cm) | Setup Baru (~25–30 cm) | Delta / Improvement |
| :--- | :--- | :--- | :--- |
| **Local Scale** | ~0.198 mm/px | **~0.1197 mm/px** | Scale reduced ~39% (finer resolution) |
| **Sampling Density** | ~5.1 px/mm | **~8.35 px/mm** | Sampling increased **+65%** |
| **Small Hole Diameter on Sensor** | ~40 px | **~66 px** | Feature ~1.65× larger |
| **Large Hole Diameter on Sensor** | ~75 px | **~124 px** | Feature ~1.65× larger |
| **Small Hole Error vs VMS (7.796 mm)** | +0.2082 mm | **+0.1138 mm** | **45.3% error reduction** |
| **Large Hole Error vs VMS (14.637 mm)** | +0.2262 mm | **+0.1980 mm** | **12.5% error reduction** |
| **Spatial Calibration Global MAE** | ~0.1000 mm | **0.0711 mm** | **28.9% error reduction** |
| **Repeatability Std (Small Hole)** | 0.0070 mm | **0.0036 mm** | **~49% improvement** |
| **Repeatability Std (Large Hole)** | 0.0057 mm | **0.0023 mm** | **~60% improvement** |

---

## 7. Data Storage & Schema Specifications

### 7.1. Registration Schema (`data/registrations/<PLATE_ID>/registration.json`)
```json
{
  "schema_version": 2,
  "registration_id": "PLATE_0F03F9D3",
  "plate_name": "Test_Plate_Batch_01",
  "reference_image": "reference.png",
  "reference_resolution": [3840, 2160],
  "coordinate_system": "reference_image",
  "holes": [
    {
      "hole_id": "B01",
      "name": "Small_Hole",
      "center": [1842.5, 1104.2],
      "size": 66.2,
      "radius": 33.1,
      "area": 3442.0,
      "contour_polygon": [[1800, 1104], "..."]
    }
  ],
  "created_at": "2026-11-07T10:10:00.000000"
}
```

### 7.2. Camera Config Schema (`camera_config.json`)
```json
{
  "camera_id": 0,
  "resolution_w": 3840,
  "resolution_h": 2160,
  "autofocus": 0,
  "focus": 467,
  "brightness": 0,
  "contrast": 130,
  "saturation": 0,
  "exposure": -4,
  "zoom_hw": 0
}
```

---

## 8. Summary & Next Development Steps

1. **360° Geometric Identity Matcher:** Implement rotation- and translation-invariant point set registration (e.g., Coherent Point Drift or Procrustes) to automatically associate live holes with nominal registered hole IDs regardless of workpiece orientation on the light table.
2. **Automated Live Annotation Overlay:** Overlay real-time nominal vs actual diameter deviations $(\Delta d = d_{\text{live}} - d_{\text{nominal}})$ directly onto the camera feed.
3. **Telecentric Optical Consideration:** As documented in experimental findings, remaining systematic positive bias on large holes is primarily influenced by edge definition, hole taper, and non-telecentric parallax. Adding a telecentric lens profile or taper calibration factor represents the primary physical enhancement path.
