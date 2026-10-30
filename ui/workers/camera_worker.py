from __future__ import annotations

import cv2
import time
from PySide6.QtCore import QThread, Signal


class CameraWorker(QThread):
    frame_ready = Signal(object, float)
    camera_error = Signal(str)
    connected = Signal(bool)

    def __init__(self, camera_id=0, width=3840, height=2160, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self._running = False

    def run(self):
        backend = cv2.CAP_MSMF if hasattr(cv2, "CAP_MSMF") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.camera_id, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            self.connected.emit(False)
            self.camera_error.emit(f"Cannot open USB camera index {self.camera_id}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.connected.emit(True)
        self._running = True
        last_emit = 0.0
        try:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    self.camera_error.emit("Camera frame read failed")
                    time.sleep(0.05)
                    continue
                now = time.perf_counter()
                # UI preview is intentionally capped to avoid excessive queued updates.
                if now - last_emit >= 1.0 / 20.0:
                    self.frame_ready.emit(frame, now)
                    last_emit = now
        finally:
            cap.release()
            self.connected.emit(False)

    def stop(self):
        self._running = False
        if self.isRunning():
            self.wait(2500)
