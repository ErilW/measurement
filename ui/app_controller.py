from __future__ import annotations

import json
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from ui.workers.camera_worker import CameraWorker


class AppController(QObject):
    frame_ready = Signal(object, float)
    camera_state_changed = Signal(bool)
    camera_error = Signal(str)

    def __init__(self, root_dir: Path):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.camera_config_path = self.root_dir / "camera_config.json"
        self.camera_worker = None
        self.camera_connected = False
        self._load_camera_config()

    def _load_camera_config(self):
        try:
            self.camera_config = json.loads(self.camera_config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.camera_config = {}

    def start_camera(self):
        if self.camera_worker and self.camera_worker.isRunning():
            return
        camera_id = int(self.camera_config.get("camera_id", 0))
        width = int(self.camera_config.get("resolution_w", 3840))
        height = int(self.camera_config.get("resolution_h", 2160))
        self.camera_worker = CameraWorker(camera_id, width, height, self)
        self.camera_worker.frame_ready.connect(self.frame_ready.emit)
        self.camera_worker.connected.connect(self._on_camera_state)
        self.camera_worker.camera_error.connect(self.camera_error.emit)
        self.camera_worker.start()

    def stop_camera(self):
        if self.camera_worker:
            self.camera_worker.stop()
            self.camera_worker = None
        self._on_camera_state(False)

    def _on_camera_state(self, connected):
        self.camera_connected = connected
        self.camera_state_changed.emit(connected)

    def shutdown(self):
        self.stop_camera()
