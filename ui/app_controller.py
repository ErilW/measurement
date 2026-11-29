"""
Central application controller.
Coordinates camera, calibration profiles, SR inference, measurement, and storage.
"""

import json
import re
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
    active_profile_changed = Signal(object)       # CalibrationProfile | None
    calibrations_list_changed = Signal()          # emitted when profiles are added/saved/deleted
    registration_changed = Signal(object, str)    # reg_dict | None, reg_path_str
    ui_mode_changed = Signal(str)                 # "user" | "research"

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

        # Active calibration profile & plate registration (single source of truth)
        self.session_path = self.data_dir / "session_state.json"
        self.session_state = self._load_session_state()
        self.ui_mode: str = self.session_state.get("ui_mode", "user")
        if self.ui_mode not in ("user", "research"):
            self.ui_mode = "user"
        self.active_profile: CalibrationProfile | None = None
        self.active_registration: dict | None = None
        self.active_registration_path: Path | None = None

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

    # ── Session state persistence ────────────────────────────────

    def _load_session_state(self) -> dict:
        if self.session_path.exists():
            try:
                data = json.loads(self.session_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def save_session_state(self, **updates):
        self.session_state.update(updates)
        try:
            self.session_path.write_text(
                json.dumps(self.session_state, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def is_research_mode(self) -> bool:
        return self.ui_mode == "research"

    def set_ui_mode(self, mode: str):
        mode = "research" if mode == "research" else "user"
        if self.ui_mode == mode:
            return
        self.ui_mode = mode
        self.save_session_state(ui_mode=mode)
        self.ui_mode_changed.emit(mode)

    def toggle_ui_mode(self):
        self.set_ui_mode("user" if self.is_research_mode() else "research")

    # ── Registration helpers ─────────────────────────────────────

    def list_registrations(self) -> list[dict]:
        """List all saved plate registrations in data/registrations sorted newest first."""
        reg_root = self.data_dir / "registrations"
        if not reg_root.exists():
            return []
        entries = []
        for json_path in reg_root.glob("*/registration.json"):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                entries.append({
                    "path": json_path,
                    "registration_id": data.get("registration_id", json_path.parent.name),
                    "plate_name": data.get("plate_name", json_path.parent.name),
                    "holes_count": len(data.get("holes", [])),
                    "calibration_profile_id": data.get("calibration_profile_id"),
                    "created_at": data.get("created_at", ""),
                })
            except Exception:
                continue
        entries.sort(key=lambda e: e.get("created_at", ""), reverse=True)
        return entries

    def load_registration_file(self, path: str | Path) -> tuple[dict | None, Path | None]:
        """Load a registration JSON, auto-prettify if bloated, and set it as active."""
        p = Path(path)
        if not p.exists():
            return None, None
        raw_text = p.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        pretty_text = self.format_registration_json(data)
        if pretty_text != raw_text and len(raw_text) - len(pretty_text) > 100:
            try:
                p.write_text(pretty_text, encoding="utf-8")
            except Exception:
                pass
        self.set_active_registration(data, p)
        return data, p

    @staticmethod
    def format_registration_json(data: dict) -> str:
        """Format registration JSON cleanly with compact coordinate arrays."""
        raw = json.dumps(data, indent=2)
        # Collapse 2-element or 3-element numeric arrays onto a single line: [x, y]
        raw = re.sub(
            r"\[\s+(-?\d+(?:\.\d+)?),\s+(-?\d+(?:\.\d+)?)\s+\]",
            r"[\1, \2]",
            raw,
        )
        raw = re.sub(
            r"\[\s+(-?\d+(?:\.\d+)?),\s+(-?\d+(?:\.\d+)?),\s+(-?\d+(?:\.\d+)?)\s+\]",
            r"[\1, \2, \3]",
            raw,
        )
        # Collapse polygon arrays of [x, y] pairs onto compact lines
        def _collapse_poly(match):
            key = match.group(1)
            body = match.group(2)
            pairs = re.findall(r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]", body)
            if not pairs:
                return match.group(0)
            return f'"{key}": [' + ", ".join(pairs) + "]"

        raw = re.sub(
            r'"(plate_boundary_polygon|contour_polygon)":\s*\[((?:\s*\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\],?)+)\s*\]',
            _collapse_poly,
            raw,
        )
        return raw

    def default_tolerance_mm(self) -> float:
        try:
            val = float(self.session_state.get("last_tolerance", 0.050))
            return val if val > 0 else 0.050
        except Exception:
            return 0.050

    def set_active_registration(self, data: dict | None, path: str | Path | None):
        self.active_registration = data
        self.active_registration_path = Path(path) if path else None
        if self.active_registration_path is not None:
            self.save_session_state(last_registration_path=str(self.active_registration_path))
        self.registration_changed.emit(
            data, str(self.active_registration_path) if self.active_registration_path else ""
        )

    # ── Calibration profile helpers ──────────────────────────────

    def set_active_profile(self, profile: CalibrationProfile | None):
        self.active_profile = profile
        if profile is not None:
            self.save_session_state(last_calibration_id=profile.profile_id)
        self.active_profile_changed.emit(profile)

    def get_active_profile(self) -> CalibrationProfile | None:
        return self.active_profile

    @staticmethod
    def is_profile_usable(profile: CalibrationProfile | None) -> bool:
        """A profile is usable for metrology if it has simple scale or planar H."""
        if profile is None:
            return False
        return bool(getattr(profile, "scale_mm_per_px", 0.0) > 0.0 or profile.H is not None)

    def find_best_profile(
        self,
        resolution_w: int | None = None,
        resolution_h: int | None = None,
    ) -> CalibrationProfile | None:
        """Pick the best usable calibration profile (last used, resolution match, or newest)."""
        profiles = self.calibration.list_profiles()
        usable = [p for p in profiles if self.is_profile_usable(p)]
        if not usable:
            return profiles[0] if profiles else None

        if resolution_w and resolution_h:
            for p in usable:
                if p.resolution_w == resolution_w and p.resolution_h == resolution_h:
                    return p

        last_id = self.session_state.get("last_calibration_id")
        if last_id:
            for p in usable:
                if p.profile_id == last_id:
                    return p

        return usable[0]

    def has_valid_calibration(self) -> bool:
        """Check if active profile can convert pixels to mm."""
        return self.is_profile_usable(self.active_profile)

    # ── Shutdown ─────────────────────────────────────────────────

    def shutdown(self):
        self.stop_camera()
