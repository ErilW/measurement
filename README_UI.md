# PySide6 UI

Install and run from repository root:

```bash
python -m pip install -r requirements-ui.txt
python main.py
```

The UI is isolated under `ui/`. Existing calibration, measurement, diagnostic, test, and camera configuration modules are retained. USB camera acquisition uses a dedicated QThread and preview updates are capped at 20 Hz.

Register supports reference capture/load, Otsu contour candidates, manual hole naming, and JSON + reference image persistence. The 360-degree geometric identity matcher and automatic live hole annotation are not implemented yet.
