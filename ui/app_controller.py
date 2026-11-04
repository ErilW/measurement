import json
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ui.workers.camera_worker import CameraWorker


class AppController(QObject):
    frame_ready = Signal(object, float)
    camera_state_changed = Signal(bool)
    camera_error = Signal(str)
    camera_profile_changed = Signal(dict)

    def __init__(self, root_dir):
        super().__init__()
        self.root_dir = Path(root_dir)
        try:
            self.camera_config = json.loads(
                (self.root_dir / "camera_config.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            self.camera_config = {}

        # Existing camera_config.json contains imaging controls, not device index.
        # Keep those settings intact and use camera 0 as the initial UVC device.
        self.camera_id = int(self.camera_config.get("camera_id", 0))
        self.camera_worker = None
        self.camera_connected = False
        self.camera_profile = {}

    def start_camera(self, profile_key="default"):
        if self.camera_worker and self.camera_worker.isRunning():
            return

        self.camera_worker = CameraWorker(
            camera_id=self.camera_id,
            profile_key=profile_key,
            parent=self,
        )
        self.camera_worker.frame_ready.connect(self.frame_ready.emit)
        self.camera_worker.connected.connect(self._set_camera_state)
        self.camera_worker.camera_error.connect(self.camera_error.emit)
        self.camera_worker.profile_ready.connect(self._set_camera_profile)
        self.camera_worker.start()

    def stop_camera(self):
        worker = self.camera_worker
        if worker:
            worker.stop()
            self.camera_worker = None
        self._set_camera_state(False)

    def _set_camera_state(self, connected):
        self.camera_connected = bool(connected)
        self.camera_state_changed.emit(self.camera_connected)

    def _set_camera_profile(self, profile):
        self.camera_profile = dict(profile)
        self.camera_profile_changed.emit(self.camera_profile)

    def shutdown(self):
        self.stop_camera()
