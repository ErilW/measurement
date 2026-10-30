import json
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from ui.workers.camera_worker import CameraWorker

class AppController(QObject):
    frame_ready = Signal(object, float)
    camera_state_changed = Signal(bool)
    camera_error = Signal(str)

    def __init__(self, root_dir):
        super().__init__()
        self.root_dir = Path(root_dir)
        try:
            self.camera_config = json.loads((self.root_dir / "camera_config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.camera_config = {}
        self.camera_worker = None
        self.camera_connected = False

    def start_camera(self):
        if self.camera_worker and self.camera_worker.isRunning():
            return
        cfg = self.camera_config
        self.camera_worker = CameraWorker(
            int(cfg.get("camera_id", 0)),
            int(cfg.get("resolution_w", 3840)),
            int(cfg.get("resolution_h", 2160)), self)
        self.camera_worker.frame_ready.connect(self.frame_ready.emit)
        self.camera_worker.connected.connect(self._set_camera_state)
        self.camera_worker.camera_error.connect(self.camera_error.emit)
        self.camera_worker.start()

    def stop_camera(self):
        worker = self.camera_worker
        if worker:
            worker.stop()
            self.camera_worker = None
        self._set_camera_state(False)

    def _set_camera_state(self, connected):
        self.camera_connected = connected
        self.camera_state_changed.emit(connected)

    def shutdown(self):
        self.stop_camera()
