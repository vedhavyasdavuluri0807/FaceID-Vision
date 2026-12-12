"""Dedicated 720p camera capture worker with latest-frame buffering and stale-frame dropping."""

from __future__ import annotations

from collections import deque
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class LatestFrameBuffer:
    """Single-slot thread-safe frame buffer that drops stale unread frames."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._timestamp: float = 0.0
        self._seq: int = 0
        self._consumed_seq: int = 0
        self.dropped_frames: int = 0

    def push(self, frame: np.ndarray, timestamp: float | None = None) -> int:
        ts = timestamp if timestamp is not None else time.perf_counter()
        with self._cond:
            if self._seq > self._consumed_seq:
                self.dropped_frames += 1
            self._frame = frame
            self._timestamp = ts
            self._seq += 1
            seq = self._seq
            self._cond.notify_all()
            return seq

    def peek_latest(self) -> tuple[np.ndarray, float, int] | None:
        with self._cond:
            if self._frame is None:
                return None
            return self._frame, self._timestamp, self._seq

    def wait_next(self, last_seq: int, timeout: float = 0.2) -> tuple[np.ndarray, float, int] | None:
        with self._cond:
            if self._seq <= last_seq:
                self._cond.wait(timeout=timeout)
            if self._frame is None or self._seq <= last_seq:
                return None
            self._consumed_seq = self._seq
            return self._frame, self._timestamp, self._seq

    def clear(self) -> None:
        with self._cond:
            self._frame = None


class CameraWorker(QThread):
    """Captures 720p webcam frames in a background thread and updates LatestFrameBuffer."""

    frame_captured = Signal(object, float)  # (np.ndarray BGR, measured_fps)
    camera_status = Signal(bool, str)

    def __init__(
        self,
        frame_buffer: LatestFrameBuffer,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
    ) -> None:
        super().__init__()
        self.frame_buffer = frame_buffer
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._stop_event = threading.Event()
        self._pause_capture = False

    def set_camera_config(self, camera_index: int, width: int, height: int) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height

    def stop(self) -> None:
        self._stop_event.set()
        self.wait(2500)

    def _open_capture(self) -> cv2.VideoCapture | None:
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.target_fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
                return cap
            cap.release()
        return None

    def run(self) -> None:
        self._stop_event.clear()
        cap = self._open_capture()
        if cap is None:
            self.camera_status.emit(
                False,
                f"Unable to open camera index {self.camera_index}. Check webcam permissions or index.",
            )
            return

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.camera_status.emit(True, f"Camera active ({actual_w}x{actual_h})")

        timestamps: deque[float] = deque(maxlen=30)
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                now = time.perf_counter()
                timestamps.append(now)
                fps = 0.0
                if len(timestamps) >= 2:
                    span = timestamps[-1] - timestamps[0]
                    if span > 0:
                        fps = (len(timestamps) - 1) / span

                self.frame_buffer.push(frame, now)
                self.frame_captured.emit(frame, fps)
        finally:
            cap.release()
            self.frame_buffer.clear()
            self.camera_status.emit(False, "Camera stopped")
