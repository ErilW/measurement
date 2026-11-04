"""USB camera capture for UGREEN CM831 and compatible UVC cameras.

Capture profiles request native device modes. Frames emitted by this worker retain
the negotiated capture resolution; preview scaling belongs to the UI only.
"""
from __future__ import annotations

import time
from typing import Any

import cv2
from PySide6.QtCore import QThread, Signal


CAMERA_PROFILES: dict[str, dict[str, Any]] = {
    "default": {
        "label": "Default / Auto",
        "width": None,
        "height": None,
        "fps": None,
        "fourcc": None,
        "strict": False,
    },
    "4k30": {
        "label": "Native 4K — 3840 × 2160 @ 30 FPS",
        "width": 3840,
        "height": 2160,
        "fps": 30,
        "fourcc": "MJPG",
        "strict": True,
    },
    "1080p60": {
        "label": "Native 1080p — 1920 × 1080 @ 60 FPS",
        "width": 1920,
        "height": 1080,
        "fps": 60,
        "fourcc": "MJPG",
        "strict": True,
    },
    "720p30": {
        "label": "Native 720p — 1280 × 720 @ 30 FPS (probe)",
        "width": 1280,
        "height": 720,
        "fps": 30,
        "fourcc": "MJPG",
        "strict": True,
    },
}


class CameraWorker(QThread):
    frame_ready = Signal(object, float)
    camera_error = Signal(str)
    connected = Signal(bool)
    profile_ready = Signal(dict)

    def __init__(self, camera_id: int = 0, profile_key: str = "default", parent=None):
        super().__init__(parent)
        self.camera_id = int(camera_id)
        self.profile_key = profile_key if profile_key in CAMERA_PROFILES else "default"
        self._running = False

    @staticmethod
    def _fourcc_text(value: float) -> str:
        code = int(value)
        if code <= 0:
            return "unknown"
        return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))

    def _open_camera(self):
        # DirectShow is generally the more useful OpenCV backend for explicit
        # UVC format negotiation on Windows. MSMF is retained as a fallback.
        backends = []
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(("DSHOW", cv2.CAP_DSHOW))
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(("MSMF", cv2.CAP_MSMF))
        backends.append(("AUTO", cv2.CAP_ANY))

        profile = CAMERA_PROFILES[self.profile_key]
        failures = []

        for backend_name, backend_id in backends:
            cap = cv2.VideoCapture(self.camera_id, backend_id)
            if not cap.isOpened():
                cap.release()
                failures.append(f"{backend_name}: could not open device")
                continue

            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if profile["fourcc"]:
                    cap.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*profile["fourcc"]),
                    )
                if profile["width"] is not None:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, profile["width"])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, profile["height"])
                    cap.set(cv2.CAP_PROP_FPS, profile["fps"])

                # The first decoded frame is the authoritative resolution check.
                ok, first_frame = cap.read()
                if not ok or first_frame is None:
                    failures.append(f"{backend_name}: no frame received")
                    cap.release()
                    continue

                actual_h, actual_w = first_frame.shape[:2]
                expected = (profile["width"], profile["height"])
                actual = (actual_w, actual_h)

                if profile["strict"] and actual != expected:
                    failures.append(
                        f"{backend_name}: requested {expected[0]}x{expected[1]}, "
                        f"device delivered {actual[0]}x{actual[1]}"
                    )
                    cap.release()
                    continue

                info = {
                    "backend": backend_name,
                    "profile_key": self.profile_key,
                    "profile_label": profile["label"],
                    "requested_width": profile["width"],
                    "requested_height": profile["height"],
                    "requested_fps": profile["fps"],
                    "actual_width": actual_w,
                    "actual_height": actual_h,
                    "reported_fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                    "fourcc": self._fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)),
                    "pixel_format_requested": profile["fourcc"] or "driver default",
                    "strict_match": (actual == expected) if profile["strict"] else True,
                }
                return cap, first_frame, info
            except Exception:
                cap.release()
                raise

        detail = "; ".join(failures) if failures else "no capture backend available"
        raise RuntimeError(
            f"Unable to start camera index {self.camera_id} with profile "
            f"'{self.profile_key}'. {detail}. Check USB connection and close other "
            "applications using the webcam."
        )

    def run(self):
        cap = None
        try:
            cap, first_frame, info = self._open_camera()
            self._running = True
            self.profile_ready.emit(info)
            self.connected.emit(True)

            frame = first_frame
            last_emit = 0.0
            preview_interval = 1.0 / 20.0  # UI preview cap; capture remains native.
            while self._running:
                if frame is None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self.camera_error.emit("Camera frame read failed.")
                        time.sleep(0.02)
                        continue

                now = time.perf_counter()
                if now - last_emit >= preview_interval:
                    # Emit the original decoded frame. Do not resize it here:
                    # measurement consumers receive the negotiated full resolution.
                    self.frame_ready.emit(frame, now)
                    last_emit = now

                frame = None
                ok, next_frame = cap.read()
                if not ok:
                    self.camera_error.emit("Camera frame read failed.")
                    time.sleep(0.02)
                    continue
                frame = next_frame

        except Exception as exc:
            self.connected.emit(False)
            self.camera_error.emit(str(exc))
        finally:
            self._running = False
            if cap is not None:
                cap.release()
            self.connected.emit(False)

    def stop(self):
        self._running = False
        if self.isRunning():
            self.wait(4000)
