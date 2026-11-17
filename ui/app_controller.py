"""
Central application controller.
Coordinates camera, calibration profiles, SR inference, measurement, and storage.
"""

import json
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from ui.workers.camera_worker import CameraWorker
from core.calibration_manager import CalibrationManager, CalibrationProfile
from core.sr_inference import SRInference
from core.storage import Storage


class AppController(QObject):
    """Single source of truth for application state and cross-module coordination."""

    # ── Signals ──────────────────────────────────────────────────
    frame_ready = Signal(object, float)           # frame, timestamp
    camera_state_changed = Signal(bool)           # connected
    camera_error = Signal(str)
    camera_info = Signal(dict)                    # {connected, actual_w, actual_h}
    autofocus_step = Signal(int, float)           # focus_val, sharpness
    autofocus_finished = Signal(int, float, str)  # best_focus, best_score, msg

    def __init__(self, root_dir):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.data_dir = self.root_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Camera state
        self.config_path = self.root_dir / "camera_config.json"
        self.camera_config = self._load_camera_config()
        self.camera_worker = None
        self.camera_connected = False
        self.actual_width = 0
        self.actual_height = 0
        self.latest_frame = None

        # Core subsystems
        self.calibration = CalibrationManager(self.data_dir)
        self.sr = SRInference(self.root_dir / "core" / "models")
        self.storage = Storage(self.data_dir)

        # Active calibration profile (selected by user)
        self.active_profile: CalibrationProfile | None = None

    # ── Camera config ────────────────────────────────────────────

    def _load_camera_config(self) -> dict:
        if self.config_path.exists():
            try:
                return json.loads(self.config_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "camera_id": 0,
            "resolution_w": 3840,
            "resolution_h": 2160,
            "autofocus": 0,
            "focus": 467,
            "brightness": 0,
            "contrast": 130,
            "saturation": 0,
            "exposure": -4,
        }

    def save_camera_config(self, config_dict: dict | None = None):
        if config_dict is not None:
            self.camera_config = config_dict
        try:
            self.config_path.write_text(
                json.dumps(self.camera_config, indent=4), encoding="utf-8"
            )
        except Exception as e:
            self.camera_error.emit(f"Failed to save camera_config.json: {e}")

    # ── Camera lifecycle ─────────────────────────────────────────

    def start_camera(self):
        if self.camera_worker and self.camera_worker.isRunning():
            return
        cfg = self.camera_config
        self.camera_worker = CameraWorker(
            camera_id=int(cfg.get("camera_id", 0)),
            width=int(cfg.get("resolution_w", 3840)),
            height=int(cfg.get("resolution_h", 2160)),
            initial_config=cfg,
            parent=self,
        )
        self.camera_worker.frame_ready.connect(self._on_frame_ready)
        self.camera_worker.connected.connect(self._on_worker_connected)
        self.camera_worker.camera_error.connect(self.camera_error.emit)
        self.camera_worker.autofocus_step.connect(self.autofocus_step.emit)
        self.camera_worker.autofocus_finished.connect(self.autofocus_finished.emit)
        self.camera_worker.start()

    def stop_camera(self):
        worker = self.camera_worker
        if worker:
            try:
                worker.stop()
            except Exception:
                pass
            self.camera_worker = None
        self._set_camera_state(False, 0, 0)

    def _on_frame_ready(self, frame, timestamp):
        self.latest_frame = frame
        self.frame_ready.emit(frame, timestamp)

    def _on_worker_connected(self, connected, actual_w, actual_h):
        self._set_camera_state(connected, actual_w, actual_h)

    def _set_camera_state(self, connected, actual_w=0, actual_h=0):
        self.camera_connected = connected
        self.actual_width = actual_w
        self.actual_height = actual_h
        self.camera_state_changed.emit(connected)
        self.camera_info.emit({
            "connected": connected,
            "actual_w": actual_w,
            "actual_h": actual_h,
        })

    def set_camera_property(self, prop_id, val):
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.set_property(prop_id, val)

    def change_resolution(self, width, height):
        self.camera_config["resolution_w"] = width
        self.camera_config["resolution_h"] = height
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.change_resolution(width, height)

    def run_software_autofocus(self):
        if self.camera_worker and self.camera_worker.isRunning():
            self.camera_worker.trigger_software_autofocus()
        else:
            self.camera_error.emit("Cannot run autofocus: camera is not running.")

    # ── Resolution helpers ───────────────────────────────────────

    def current_resolution_str(self) -> str:
        """Return current resolution as 'WxH' string."""
        w = int(self.camera_config.get("resolution_w", 3840))
        h = int(self.camera_config.get("resolution_h", 2160))
        return f"{w}x{h}"

    # ── Calibration profile helpers ──────────────────────────────

    def set_active_profile(self, profile: CalibrationProfile | None):
        self.active_profile = profile

    def get_active_profile(self) -> CalibrationProfile | None:
        return self.active_profile

    def has_valid_calibration(self) -> bool:
        """Check if active profile has both K and H."""
        if self.active_profile is None:
            return False
        return (
            self.active_profile.camera_matrix is not None
            and self.active_profile.H is not None
        )

    # ── Shutdown ─────────────────────────────────────────────────

    def shutdown(self):
        self.stop_camera()
