"""Dedicated CPU inference worker consuming only the newest frame."""

from __future__ import annotations

from collections import deque
import threading
import time

from PySide6.QtCore import QThread, Signal

from faceid_vision.vision.pipeline import FaceRecognitionPipeline
from faceid_vision.workers.camera_worker import LatestFrameBuffer


class InferenceWorker(QThread):
    """Runs YuNet + FastFaceTracker + SFace on the latest frame without blocking UI/capture."""

    inference_ready = Signal(object)  # FrameInferenceResult
    inference_error = Signal(str)

    def __init__(
        self,
        frame_buffer: LatestFrameBuffer,
        pipeline: FaceRecognitionPipeline,
    ) -> None:
        super().__init__()
        self.frame_buffer = frame_buffer
        self.pipeline = pipeline
        self._stop_event = threading.Event()
        self._paused = False

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._stop_event.set()
        self.wait(2500)

    def run(self) -> None:
        self._stop_event.clear()
        last_seq = 0
        timestamps: deque[float] = deque(maxlen=30)
        while not self._stop_event.is_set():
            item = self.frame_buffer.wait_next(last_seq, timeout=0.15)
            if item is None or self._paused:
                continue
            frame, capture_ts, seq = item
            last_seq = seq
            try:
                now = time.perf_counter()
                timestamps.append(now)
                det_fps = 0.0
                if len(timestamps) >= 2:
                    span = timestamps[-1] - timestamps[0]
                    if span > 0:
                        det_fps = (len(timestamps) - 1) / span
                result = self.pipeline.process_frame(
                    frame,
                    capture_timestamp=capture_ts,
                    detection_fps=det_fps,
                )
                self.inference_ready.emit(result)
            except Exception as exc:
                self.inference_error.emit(str(exc))
