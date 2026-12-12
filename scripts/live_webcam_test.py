"""Interactive live laptop webcam performance & recognition test harness."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import sys
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faceid_vision.config import AppConfig
from faceid_vision.models_manager import ensure_models
from faceid_vision.security.keystore import LocalKeyStore
from faceid_vision.storage.database import BiometricDatabase
from faceid_vision.ui.pages.live_page import LiveRecognitionPage
from faceid_vision.ui.theme import APP_STYLESHEET
from faceid_vision.utils import ProcessMonitor
from faceid_vision.vision.pipeline import FaceRecognitionPipeline, FrameInferenceResult
from faceid_vision.workers import CameraWorker, InferenceWorker, LatestFrameBuffer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run live laptop webcam test measuring FPS, latency, CPU, RAM, and dropped frames."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional duration in seconds before auto-closing (0 = interactive until window closed).",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam device index.")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    cfg.camera_index = args.camera_index
    cfg.ensure_directories()
    ensure_models(cfg.models_dir)

    ks = LocalKeyStore(cfg.keystore_dir)
    key_id, dek = ks.get_or_create_dek()
    db = BiometricDatabase(cfg.db_path)
    pipeline = FaceRecognitionPipeline(cfg)
    gallery = db.load_active_recognition_gallery(dek=dek, key_id=key_id)
    pipeline.update_gallery(gallery, offline_authorized=True, authorization_note="Live webcam test")

    app = QApplication.instance() or QApplication(sys.argv)
    page = LiveRecognitionPage()
    page.setWindowTitle("FaceID Vision — Live Webcam Test")
    page.resize(1120, 760)
    page.setStyleSheet(APP_STYLESHEET)

    frame_buffer = LatestFrameBuffer()
    cam_worker = CameraWorker(
        frame_buffer=frame_buffer,
        camera_index=cfg.camera_index,
        width=cfg.camera_width,
        height=cfg.camera_height,
        target_fps=cfg.camera_fps,
    )
    inf_worker = InferenceWorker(frame_buffer=frame_buffer, pipeline=pipeline)
    monitor = ProcessMonitor()

    camera_fps_samples: list[float] = []
    display_fps_samples: list[float] = []
    det_fps_samples: list[float] = []
    rec_latency_samples: list[float] = []
    e2e_latency_samples: list[float] = []
    cpu_samples: list[float] = []
    ram_samples: list[float] = []
    actual_resolution = ["unknown"]

    def _on_status(running: bool, text: str) -> None:
        page.set_camera_running(running, text)
        if running and "(" in text:
            actual_resolution[0] = text

    def _on_frame(frame_bgr, fps: float) -> None:
        page.on_frame(frame_bgr, fps)
        if fps > 0:
            camera_fps_samples.append(fps)
        if page.video_canvas.display_fps > 0:
            display_fps_samples.append(page.video_canvas.display_fps)

    def _on_inference(res: FrameInferenceResult) -> None:
        page.on_inference(res)
        if res.detection_fps > 0:
            det_fps_samples.append(res.detection_fps)
        rec_latency_samples.append(res.inference_ms)
        if res.capture_timestamp > 0:
            e2e_latency_samples.append((time.perf_counter() - res.capture_timestamp) * 1000.0)

    def _sample_sys() -> None:
        st = monitor.sample()
        cpu_samples.append(st.cpu_percent)
        ram_samples.append(st.ram_mb)
        page.update_system_stats(st.cpu_percent, st.ram_mb, frame_buffer.dropped_frames)

    cam_worker.camera_status.connect(_on_status)
    cam_worker.frame_captured.connect(_on_frame)
    inf_worker.inference_ready.connect(_on_inference)
    page.start_camera_requested.connect(lambda: (inf_worker.start() if not inf_worker.isRunning() else None, cam_worker.start() if not cam_worker.isRunning() else None))
    page.stop_camera_requested.connect(lambda: (cam_worker.stop(), inf_worker.stop()))

    sys_timer = QTimer()
    sys_timer.setInterval(500)
    sys_timer.timeout.connect(_sample_sys)
    sys_timer.start()

    if args.duration > 0:
        QTimer.singleShot(int(args.duration * 1000), page.close)

    inf_worker.start()
    cam_worker.start()
    page.show()
    exit_code = app.exec()

    sys_timer.stop()
    cam_worker.stop()
    inf_worker.stop()
    db.close()

    def _avg(xs: list[float]) -> float:
        return statistics.mean(xs) if xs else 0.0

    print("\n=== Live Webcam Performance Report ===")
    print(f"Camera Status:        {actual_resolution[0]}")
    print(f"Camera FPS (mean):    {_avg(camera_fps_samples):.2f} FPS ({len(camera_fps_samples)} samples)")
    print(f"Display FPS (mean):   {_avg(display_fps_samples):.2f} FPS ({len(display_fps_samples)} samples)")
    print(f"Detection FPS (mean): {_avg(det_fps_samples):.2f} FPS ({len(det_fps_samples)} samples)")
    print(f"Recognition Latency:  {_avg(rec_latency_samples):.2f} ms mean")
    print(f"End-to-End Latency:   {_avg(e2e_latency_samples):.2f} ms mean")
    print(f"Process CPU Usage:    {_avg(cpu_samples):.2f}% mean")
    print(f"Process RAM Usage:    {_avg(ram_samples):.1f} MB mean")
    print(f"Dropped Frames:       {frame_buffer.dropped_frames}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
