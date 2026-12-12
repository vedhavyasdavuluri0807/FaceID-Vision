"""Measure real CPU inference latency for YuNet + SFace on this machine."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faceid_vision.config import AppConfig
from faceid_vision.models_manager import ensure_models
from faceid_vision.vision.detector import YuNetDetector
from faceid_vision.vision.pipeline import configure_opencv_runtime
from faceid_vision.vision.recognizer import SFaceRecognizer
from faceid_vision.workers.camera_worker import preferred_camera_backends


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark YuNet + SFace CPU latency on 720p frames.")
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to benchmark.")
    parser.add_argument("--use-webcam", action="store_true", help="Read live frames from webcam 0.")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    ensure_models(cfg.models_dir)
    tuning = configure_opencv_runtime()
    detector = YuNetDetector(cfg.yunet_path)
    recognizer = SFaceRecognizer(cfg.sface_path)

    sample_row = np.array(
        [400, 200, 160, 180, 445, 260, 515, 260, 480, 295, 450, 335, 510, 335, 0.99],
        dtype=np.float32,
    )

    cap = None
    if args.use_webcam:
        for backend in preferred_camera_backends():
            candidate = cv2.VideoCapture(cfg.camera_index, backend)
            if candidate.isOpened():
                cap = candidate
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                break
            candidate.release()
    print(f"Runtime tuning: {tuning}")

    rng = np.random.default_rng(0)
    synthetic = rng.integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)

    # Warm-up
    detector.detect(synthetic)
    recognizer.extract_embedding(synthetic, sample_row)

    det_times: list[float] = []
    rec_times: list[float] = []

    try:
        for _ in range(args.frames):
            frame = synthetic
            if cap is not None and cap.isOpened():
                ok, cam_frame = cap.read()
                if ok and cam_frame is not None:
                    frame = cam_frame

            t0 = time.perf_counter()
            faces = detector.detect(frame)
            t1 = time.perf_counter()
            det_times.append((t1 - t0) * 1000.0)

            row = faces[0].raw_yunet_row if faces else sample_row
            t2 = time.perf_counter()
            recognizer.extract_embedding(frame, row)
            t3 = time.perf_counter()
            rec_times.append((t3 - t2) * 1000.0)
    finally:
        if cap is not None:
            cap.release()

    det_mean = statistics.mean(det_times)
    rec_mean = statistics.mean(rec_times)
    combined_mean = det_mean + rec_mean
    # Note: pipeline runs SFace every N=3 frames (or on rapid motion), so amortized frame time is lower
    amortized_ms = det_mean + (rec_mean / float(cfg.inference_embed_interval_frames))

    print(f"Frames measured: {args.frames} (720p 1280x720, CPU-only)")
    print(f"YuNet detection latency: mean={det_mean:.2f} ms, p95={np.percentile(det_times, 95):.2f} ms")
    print(f"SFace embedding latency: mean={rec_mean:.2f} ms, p95={np.percentile(rec_times, 95):.2f} ms")
    print(f"Combined single-face full frame latency: {combined_mean:.2f} ms (~{1000.0 / combined_mean:.1f} FPS)")
    print(
        f"Amortized tracking latency (embed interval={cfg.inference_embed_interval_frames}): "
        f"{amortized_ms:.2f} ms (~{1000.0 / amortized_ms:.1f} FPS)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
