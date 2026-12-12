"""YuNet CPU-optimized face detector wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class DetectedFace:
    """Single detected face in original frame coordinates."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    score: float
    landmarks: np.ndarray  # shape (5, 2) float32
    raw_yunet_row: np.ndarray  # shape (15,) float32 for SFace alignCrop


class YuNetDetector:
    """Wrapper around OpenCV FaceDetectorYN (YuNet) with fast downscaled inference."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.30,
        top_k: int = 50,
        detect_max_width: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YuNet model not found at {self.model_path}")
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.detect_max_width = detect_max_width
        self._input_size: tuple[int, int] = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            self._input_size,
            score_threshold,
            nms_threshold,
            top_k,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def set_thresholds(self, score_threshold: float, nms_threshold: float) -> None:
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._detector.setScoreThreshold(score_threshold)
        self._detector.setNMSThreshold(nms_threshold)

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR frame and return coordinates in original frame space."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_w <= 0 or orig_h <= 0:
            return []

        if self.detect_max_width > 0 and orig_w > self.detect_max_width:
            scale = self.detect_max_width / float(orig_w)
            det_w = self.detect_max_width
            det_h = max(32, int(round(orig_h * scale)))
            det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            inv_x = orig_w / float(det_w)
            inv_y = orig_h / float(det_h)
        else:
            det_frame = frame_bgr
            det_w, det_h = orig_w, orig_h
            inv_x = 1.0
            inv_y = 1.0

        if self._input_size != (det_w, det_h):
            self._detector.setInputSize((det_w, det_h))
            self._input_size = (det_w, det_h)

        _, raw_faces = self._detector.detect(det_frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for row in raw_faces:
            scaled = row.astype(np.float32, copy=True)
            if inv_x != 1.0 or inv_y != 1.0:
                scaled[0::2] = np.where(np.arange(15)[0::2] < 14, scaled[0::2] * inv_x, scaled[0::2])
                scaled[1::2] = scaled[1::2] * inv_y

            x = max(0, int(round(float(scaled[0]))))
            y = max(0, int(round(float(scaled[1]))))
            w = max(1, int(round(float(scaled[2]))))
            h = max(1, int(round(float(scaled[3]))))
            score = float(scaled[14])
            landmarks = scaled[4:14].reshape(5, 2).copy()

            results.append(
                DetectedFace(
                    bbox=(x, y, w, h),
                    score=score,
                    landmarks=landmarks,
                    raw_yunet_row=scaled,
                )
            )

        # Largest/highest-confidence faces first
        results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return results
