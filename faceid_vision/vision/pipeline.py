"""Unified real-time face detection, tracking, and recognition pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time

import cv2
import numpy as np

from faceid_vision.config import AppConfig
from faceid_vision.storage.database import DecryptedProfileEmbeddings
from faceid_vision.utils.platform_info import PlatformInfo, get_platform_info
from faceid_vision.vision.detector import DetectedFace, YuNetDetector
from faceid_vision.vision.recognizer import SFaceRecognizer
from faceid_vision.vision.tracker import FastFaceTracker


def configure_opencv_runtime(platform_info: PlatformInfo | None = None) -> dict[str, object]:
    """Tune OpenCV CPU threading and SIMD/OpenCL settings for Apple Silicon, Intel, and Windows."""
    info = platform_info or get_platform_info()
    cv2.setUseOptimized(True)
    cpu_count = os.cpu_count() or 4
    if info.is_apple_silicon:
        # Disable OpenCL on Apple Silicon so ONNX CPU NEON runs without GPU copy overhead
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(False)
        threads = max(2, min(6, cpu_count))
    else:
        threads = max(2, min(8, cpu_count))
    cv2.setNumThreads(threads)
    return {
        "optimized": bool(cv2.useOptimized()),
        "threads": int(cv2.getNumThreads()),
        "opencl": bool(cv2.ocl.useOpenCL()) if cv2.ocl.haveOpenCL() else False,
        "platform": info.display_label,
    }


@dataclass(frozen=True, slots=True)
class FaceAnnotation:
    """Renderable overlay annotation for a single detected/tracked face."""

    track_id: int
    bbox: tuple[int, int, int, int]
    profile_id: str | None
    display_name: str
    confidence: float
    detection_score: float
    is_known: bool
    landmarks: np.ndarray


@dataclass(frozen=True, slots=True)
class FrameInferenceResult:
    """Full output of processing one camera frame."""

    frame_index: int
    annotations: list[FaceAnnotation]
    inference_ms: float
    detected_count: int
    recognized_names: list[str]
    offline_authorized: bool
    authorization_note: str
    capture_timestamp: float = 0.0
    detection_fps: float = 0.0


@dataclass(frozen=True, slots=True)
class RegistrationSample:
    """Validated facial sample captured during enrollment."""

    ok: bool
    message: str
    embedding: np.ndarray | None = None
    quality_score: float = 0.0
    bbox: tuple[int, int, int, int] | None = None


class FaceRecognitionPipeline:
    """Thread-safe recognition engine coordinating YuNet, FastFaceTracker, and SFace."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._gallery: list[DecryptedProfileEmbeddings] = []
        self._offline_authorized = True
        self._authorization_note = "Offline local mode"
        self._frame_index = 0
        self.runtime_tuning = configure_opencv_runtime()

        self.detector = YuNetDetector(
            model_path=config.yunet_path,
            score_threshold=config.detection_score_threshold,
            nms_threshold=config.detection_nms_threshold,
        )
        self.recognizer = SFaceRecognizer(model_path=config.sface_path)
        self.tracker = FastFaceTracker(
            max_age_frames=config.tracker_max_age_frames,
            iou_threshold=config.tracker_iou_threshold,
        )

    def update_gallery(
        self,
        gallery: list[DecryptedProfileEmbeddings],
        *,
        offline_authorized: bool = True,
        authorization_note: str = "Authorized",
    ) -> None:
        """Replace active in-memory gallery and clear cached track identities."""
        with self._lock:
            self._gallery = list(gallery)
            self._offline_authorized = offline_authorized
            self._authorization_note = authorization_note
            self.tracker.reset()

    def set_thresholds(
        self,
        *,
        recognition_cosine_threshold: float | None = None,
        detection_score_threshold: float | None = None,
        embed_interval_frames: int | None = None,
    ) -> None:
        with self._lock:
            if recognition_cosine_threshold is not None:
                self.config.recognition_cosine_threshold = recognition_cosine_threshold
            if detection_score_threshold is not None:
                self.config.detection_score_threshold = detection_score_threshold
                self.detector.set_thresholds(
                    detection_score_threshold,
                    self.config.detection_nms_threshold,
                )
            if embed_interval_frames is not None:
                self.config.inference_embed_interval_frames = max(1, embed_interval_frames)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        capture_timestamp: float = 0.0,
        detection_fps: float = 0.0,
    ) -> FrameInferenceResult:
        """Run detection, tracking, and conditional embedding matching on a BGR frame."""
        t0 = time.perf_counter()
        with self._lock:
            self._frame_index += 1
            frame_idx = self._frame_index
            gallery = self._gallery
            threshold = self.config.recognition_cosine_threshold
            interval = self.config.inference_embed_interval_frames
            authorized = self._offline_authorized
            auth_note = self._authorization_note

            detections: list[DetectedFace] = self.detector.detect(frame_bgr)
            tracked_pairs = self.tracker.update(detections)

            for track, det in tracked_pairs:
                if not authorized:
                    track.profile_id = None
                    track.display_name = "Sync Required"
                    track.similarity = 0.0
                    track.is_known = False
                elif track.needs_embedding(frame_idx, interval):
                    emb = self.recognizer.extract_embedding(frame_bgr, det.raw_yunet_row)
                    match = self.recognizer.match_gallery(emb, gallery, threshold)
                    track.record_identity(
                        frame_idx=frame_idx,
                        profile_id=match.profile_id,
                        display_name=match.display_name,
                        similarity=match.similarity,
                        threshold=threshold,
                    )

            # Enforce per-frame multi-face exclusivity: same profile_id cannot match two faces at once
            best_by_profile: dict[str, tuple[int, float]] = {}
            for track, _ in tracked_pairs:
                if track.is_known and track.profile_id is not None:
                    prev = best_by_profile.get(track.profile_id)
                    if prev is None or track.similarity > prev[1]:
                        best_by_profile[track.profile_id] = (track.track_id, track.similarity)

            annotations: list[FaceAnnotation] = []
            recognized_names: list[str] = []

            for track, det in tracked_pairs:
                ann_known = track.is_known
                ann_pid = track.profile_id
                ann_name = track.display_name
                ann_conf = track.similarity

                if ann_known and ann_pid is not None:
                    winner_tid, _ = best_by_profile[ann_pid]
                    if winner_tid != track.track_id:
                        ann_known = False
                        ann_pid = None
                        ann_name = "Unknown"
                        ann_conf = 0.0

                if ann_known and ann_name not in recognized_names:
                    recognized_names.append(ann_name)

                annotations.append(
                    FaceAnnotation(
                        track_id=track.track_id,
                        bbox=track.bbox,
                        profile_id=ann_pid,
                        display_name=ann_name,
                        confidence=ann_conf,
                        detection_score=det.score,
                        is_known=ann_known,
                        landmarks=det.landmarks,
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FrameInferenceResult(
            frame_index=frame_idx,
            annotations=annotations,
            inference_ms=elapsed_ms,
            detected_count=len(annotations),
            recognized_names=recognized_names,
            offline_authorized=authorized,
            authorization_note=auth_note,
            capture_timestamp=capture_timestamp,
            detection_fps=detection_fps,
        )

    def capture_registration_sample(
        self,
        frame_bgr: np.ndarray,
        min_face_width_px: int = 72,
        min_detection_score: float = 0.82,
        existing_embeddings: list[np.ndarray] | None = None,
    ) -> RegistrationSample:
        """Validate single-person framing, lighting, sharpness, and diversity before enrollment."""
        with self._lock:
            detections = self.detector.detect(frame_bgr)
            if not detections:
                return RegistrationSample(ok=False, message="No face detected. Look at the camera.")
            if len(detections) > 1:
                return RegistrationSample(
                    ok=False,
                    message="Multiple faces in view. Ensure only the person enrolling is framed.",
                )

            det = detections[0]
            x, y, w, h = det.bbox
            fh, fw = frame_bgr.shape[:2]
            scaled_min = min(min_face_width_px, max(56, int(fw * 0.09)))
            if w < scaled_min or h < scaled_min:
                return RegistrationSample(
                    ok=False,
                    message="Move slightly closer to the camera for higher facial detail.",
                    bbox=det.bbox,
                )
            if x < 6 or y < 6 or (x + w) > (fw - 6) or (y + h) > (fh - 6):
                return RegistrationSample(
                    ok=False,
                    message="Center your face inside the frame (avoid edge clipping).",
                    bbox=det.bbox,
                )
            if det.score < min_detection_score:
                return RegistrationSample(
                    ok=False,
                    message="Face confidence too low. Improve lighting and face the camera.",
                    bbox=det.bbox,
                )

            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(fw, x + w), min(fh, y + h)
            crop = frame_bgr[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            mean_luma = float(gray.mean())
            if mean_luma < 40.0:
                return RegistrationSample(
                    ok=False,
                    message="Face is too dark. Increase front lighting and try again.",
                    bbox=det.bbox,
                )
            if mean_luma > 230.0:
                return RegistrationSample(
                    ok=False,
                    message="Face is overexposed. Reduce direct glare and try again.",
                    bbox=det.bbox,
                )

            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < 30.0:
                return RegistrationSample(
                    ok=False,
                    message="Frame is slightly blurry. Hold still briefly.",
                    bbox=det.bbox,
                )

            emb = self.recognizer.extract_embedding(frame_bgr, det.raw_yunet_row)
            if existing_embeddings:
                max_dup = max(
                    self.recognizer.cosine_similarity(emb, prev) for prev in existing_embeddings
                )
                if max_dup >= 0.985:
                    return RegistrationSample(
                        ok=False,
                        message="Sample is nearly identical to a previous one. Turn head slightly for angle diversity.",
                        bbox=det.bbox,
                    )

            luma_score = 1.0 - min(1.0, abs(mean_luma - 135.0) / 135.0)
            quality = min(
                1.0,
                (det.score * 0.5)
                + (min(sharpness, 200.0) / 200.0) * 0.3
                + (luma_score * 0.2),
            )
            return RegistrationSample(
                ok=True,
                message="Sample captured.",
                embedding=emb,
                quality_score=round(quality, 4),
                bbox=det.bbox,
            )
