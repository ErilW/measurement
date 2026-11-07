"""Dedicated QThread for USB camera acquisition via DirectShow / MSMF."""

import queue
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class CameraWorker(QThread):
    """Background worker that captures frames from a USB camera.

    All mutable settings are changed through thread-safe command methods
    that enqueue work onto an internal :class:`queue.Queue`.
    """

    frame_ready = Signal(object, float)         # frame (BGR ndarray), timestamp
    camera_error = Signal(str)
    connected = Signal(bool, int, int)           # is_connected, actual_w, actual_h
    autofocus_step = Signal(int, float)          # current_focus, sharpness
    autofocus_finished = Signal(int, float, str) # best_focus, best_sharpness, msg

    def __init__(
        self,
        camera_id: int = 0,
        width: int = 3840,
        height: int = 2160,
        initial_config: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._camera_id = camera_id
        self._width = width
        self._height = height
        self._initial_config = initial_config or {}
        self._running: bool = False
        self._cmd_queue: queue.Queue[tuple] = queue.Queue()

    # ------------------------------------------------------------------
    # Thread-safe command API
    # ------------------------------------------------------------------

    def set_property(self, prop_id: int, val: float) -> None:
        """Enqueue a property change for the capture device."""
        self._cmd_queue.put(("set_prop", prop_id, float(val)))

    def change_resolution(self, width: int, height: int) -> None:
        """Enqueue a resolution change."""
        self._cmd_queue.put(("set_res", int(width), int(height)))

    def trigger_software_autofocus(self) -> None:
        """Enqueue a software autofocus sweep."""
        self._cmd_queue.put(("software_af",))

    # ------------------------------------------------------------------
    # QThread entry point
    # ------------------------------------------------------------------

    def run(self) -> None:  # noqa: C901 – inherently complex acquisition loop
        """Open the camera, apply settings, and stream frames."""
        cap = self._open_camera()
        if cap is None:
            self.connected.emit(False, 0, 0)
            self.camera_error.emit("Failed to open camera device.")
            return

        # Prefer YUY2 FOURCC
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"YUY2"))
        except Exception:
            pass

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._apply_initial_settings(cap)
        self.connected.emit(True, actual_w, actual_h)

        self._running = True
        last_emit_time: float = 0.0
        min_interval: float = 0.040  # ~25 fps

        try:
            while self._running:
                # ── Process queued commands ────────────────────────
                while not self._cmd_queue.empty():
                    try:
                        cmd = self._cmd_queue.get_nowait()
                    except queue.Empty:
                        break

                    if cmd[0] == "set_prop":
                        cap.set(cmd[1], cmd[2])
                    elif cmd[0] == "set_res":
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cmd[1])
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cmd[2])
                    elif cmd[0] == "software_af":
                        self._execute_software_autofocus(cap)

                # ── Read frame ────────────────────────────────────
                ret, frame = cap.read()
                if not ret or frame is None:
                    self.camera_error.emit("Frame capture failed.")
                    time.sleep(0.040)
                    continue

                now = time.monotonic()
                if now - last_emit_time >= min_interval:
                    self.frame_ready.emit(frame, now)
                    last_emit_time = now
                else:
                    # Yield CPU to avoid busy-spin
                    time.sleep(max(0.0, min_interval - (now - last_emit_time)))
        finally:
            cap.release()
            self.connected.emit(False, 0, 0)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Signal the acquisition loop to stop and wait up to 3 s."""
        self._running = False
        self.wait(3000)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _open_camera(self) -> cv2.VideoCapture | None:
        """Try DirectShow, then MSMF, then the default backend."""
        backends = [
            cv2.CAP_DSHOW,
            cv2.CAP_MSMF,
            cv2.CAP_ANY,
        ]
        for backend in backends:
            try:
                cap = cv2.VideoCapture(self._camera_id, backend)
                if cap.isOpened():
                    return cap
                cap.release()
            except Exception:
                continue
        return None

    def _apply_initial_settings(self, cap: cv2.VideoCapture) -> None:
        """Apply settings from the initial config dict."""
        cfg = self._initial_config

        if cfg.get("autofocus", False):
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        else:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, float(cfg.get("focus", 0)))

        if "brightness" in cfg:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, float(cfg["brightness"]))
        if "contrast" in cfg:
            cap.set(cv2.CAP_PROP_CONTRAST, float(cfg["contrast"]))
        if "saturation" in cfg:
            cap.set(cv2.CAP_PROP_SATURATION, float(cfg["saturation"]))
        if "exposure" in cfg:
            cap.set(cv2.CAP_PROP_EXPOSURE, float(cfg["exposure"]))

    @staticmethod
    def _compute_sharpness(frame: np.ndarray) -> float:
        """Return Laplacian variance of the centre 50 % of *frame*."""
        h, w = frame.shape[:2]
        y0, y1 = h // 4, 3 * h // 4
        x0, x1 = w // 4, 3 * w // 4
        roi = frame[y0:y1, x0:x1]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())

    def _execute_software_autofocus(self, cap: cv2.VideoCapture) -> None:
        """Run a coarse + fine sweep to find the sharpest focus value."""
        # Disable hardware autofocus during sweep
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

        best_focus: int = 0
        best_sharpness: float = -1.0

        # ── Coarse sweep: 0 → 750, step 30 ───────────────────────
        for focus in range(0, 751, 30):
            if not self._running:
                self.autofocus_finished.emit(best_focus, best_sharpness, "Cancelled")
                return
            cap.set(cv2.CAP_PROP_FOCUS, float(focus))
            time.sleep(0.150)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            sharpness = self._compute_sharpness(frame)
            self.autofocus_step.emit(focus, sharpness)
            if sharpness > best_sharpness:
                best_sharpness = sharpness
                best_focus = focus

        # ── Fine sweep: best ± 30, step 5 ────────────────────────
        fine_start = max(0, best_focus - 30)
        fine_end = min(750, best_focus + 30)
        for focus in range(fine_start, fine_end + 1, 5):
            if not self._running:
                self.autofocus_finished.emit(best_focus, best_sharpness, "Cancelled")
                return
            cap.set(cv2.CAP_PROP_FOCUS, float(focus))
            time.sleep(0.150)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            sharpness = self._compute_sharpness(frame)
            self.autofocus_step.emit(focus, sharpness)
            if sharpness > best_sharpness:
                best_sharpness = sharpness
                best_focus = focus

        # Apply final best focus
        cap.set(cv2.CAP_PROP_FOCUS, float(best_focus))
        self.autofocus_finished.emit(
            best_focus,
            best_sharpness,
            f"Best focus: {best_focus} (sharpness {best_sharpness:.1f})",
        )
