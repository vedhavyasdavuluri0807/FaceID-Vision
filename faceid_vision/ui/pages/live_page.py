"""Live Recognition Page with 720p webcam preview and full real-time telemetry."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.ui.theme import BORDER_GRAY, COBALT_BLUE, TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame, MetricTile, StatusPill, VideoCanvasWidget
from faceid_vision.vision.pipeline import FrameInferenceResult


class LiveRecognitionPage(QWidget):
    """Real-time webcam face detection, multi-face tracking, and enrolled recognition."""

    start_camera_requested = Signal()
    stop_camera_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Live Recognition")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "720p multi-face YuNet + SFace CPU inference with stale-frame dropping and zero-lag bounding boxes."
        )
        subtitle.setProperty("class", "page-subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.camera_pill = StatusPill("Camera Idle", "neutral")
        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setProperty("class", "primary-btn")
        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.setProperty("class", "secondary-btn")
        self.stop_btn.setEnabled(False)

        header.addWidget(self.camera_pill)
        header.addWidget(self.start_btn)
        header.addWidget(self.stop_btn)
        root.addLayout(header)

        self._profile_pixmaps: dict[str, QPixmap] = {}

        # Video canvas card + Recognized Profile Spotlight
        stage_row = QHBoxLayout()
        stage_row.setSpacing(12)

        canvas_card = CardFrame()
        canvas_layout = QVBoxLayout(canvas_card)
        canvas_layout.setContentsMargins(10, 10, 10, 10)
        self.video_canvas = VideoCanvasWidget("Click 'Start Camera' to begin 720p live recognition")
        canvas_layout.addWidget(self.video_canvas, 1)
        stage_row.addWidget(canvas_card, 1)

        spotlight_card = CardFrame()
        spotlight_card.setFixedWidth(220)
        sp_layout = QVBoxLayout(spotlight_card)
        sp_layout.setContentsMargins(14, 14, 14, 14)
        sp_layout.setSpacing(8)
        sp_title = QLabel("Recognized Profile")
        sp_title.setProperty("class", "section-title")
        self.recognized_photo_lbl = QLabel("No active\nrecognition")
        self.recognized_photo_lbl.setFixedSize(190, 160)
        self.recognized_photo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recognized_photo_lbl.setStyleSheet(
            f"background-color: #09090B; border: 1px solid {BORDER_GRAY}; border-radius: 8px; color: {TEXT_SECONDARY}; font-size: 11px;"
        )
        self.recognized_name_lbl = QLabel("Waiting...")
        self.recognized_name_lbl.setStyleSheet(f"color: {COBALT_BLUE}; font-weight: 700; font-size: 14px; border: none;")
        self.recognized_name_lbl.setWordWrap(True)
        self.recognized_meta_lbl = QLabel("Decrypted profile photo displays here when matched.")
        self.recognized_meta_lbl.setWordWrap(True)
        self.recognized_meta_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        sp_layout.addWidget(sp_title)
        sp_layout.addWidget(self.recognized_photo_lbl)
        sp_layout.addWidget(self.recognized_name_lbl)
        sp_layout.addWidget(self.recognized_meta_lbl)
        sp_layout.addStretch(1)
        stage_row.addWidget(spotlight_card)

        root.addLayout(stage_row, 1)

        # Live telemetry grid (Camera FPS, Display FPS, Detection FPS, Recognition Latency, E2E Latency, CPU/RAM, Dropped, Recognized)
        metrics = QGridLayout()
        metrics.setSpacing(10)
        self.fps_tile = MetricTile("Camera FPS", "0.0 FPS")
        self.display_fps_tile = MetricTile("Display FPS", "0.0 FPS")
        self.det_fps_tile = MetricTile("Detection FPS", "0.0 FPS")
        self.latency_tile = MetricTile("Recognition Latency", "-- ms")
        self.e2e_tile = MetricTile("End-to-End Latency", "-- ms")
        self.sys_tile = MetricTile("CPU / RAM", "-- % · -- MB")
        self.dropped_tile = MetricTile("Dropped Frames", "0")
        self.names_tile = MetricTile("Detected / Recognized", "0 · None")

        tiles = [
            self.fps_tile,
            self.display_fps_tile,
            self.det_fps_tile,
            self.latency_tile,
            self.e2e_tile,
            self.sys_tile,
            self.dropped_tile,
            self.names_tile,
        ]
        for idx, tile in enumerate(tiles):
            metrics.addWidget(tile, idx // 4, idx % 4)
        root.addLayout(metrics)

        self.policy_banner = QLabel("")
        self.policy_banner.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        root.addWidget(self.policy_banner)

        self.start_btn.clicked.connect(self.start_camera_requested.emit)
        self.stop_btn.clicked.connect(self.stop_camera_requested.emit)

    def set_camera_running(self, running: bool, status_text: str) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.camera_pill.set_status(status_text, "cobalt" if running else "neutral")
        if not running:
            self.video_canvas.clear_frame(status_text)

    def on_frame(self, frame_bgr, fps: float) -> None:
        self.video_canvas.update_frame(frame_bgr)
        self.fps_tile.set_value(f"{fps:.1f} FPS")
        self.display_fps_tile.set_value(f"{self.video_canvas.display_fps:.1f} FPS")

    def set_profile_pixmaps(self, pixmaps: dict[str, QPixmap]) -> None:
        self._profile_pixmaps = dict(pixmaps)

    def on_inference(self, result: FrameInferenceResult) -> None:
        self.video_canvas.set_annotations(result.annotations)
        self.det_fps_tile.set_value(f"{result.detection_fps:.1f} FPS")
        self.latency_tile.set_value(f"{result.inference_ms:.1f} ms")
        if result.capture_timestamp > 0:
            e2e_ms = max(0.0, (time.perf_counter() - result.capture_timestamp) * 1000.0)
            self.e2e_tile.set_value(f"{e2e_ms:.1f} ms")
        names = ", ".join(result.recognized_names) if result.recognized_names else "Unknown / None"
        self.names_tile.set_value(f"{result.detected_count} · {names}")
        self.policy_banner.setText(f"Authorization policy: {result.authorization_note}")

        known_anns = [a for a in result.annotations if a.is_known and a.profile_id]
        if known_anns:
            top = max(known_anns, key=lambda a: a.confidence)
            self.recognized_name_lbl.setText(top.display_name)
            self.recognized_meta_lbl.setText(
                f"Similarity: {top.confidence:.2f}\nUUID: {top.profile_id[:18]}..."
            )
            pix = self._profile_pixmaps.get(top.profile_id or "")
            if pix is not None and not pix.isNull():
                self.recognized_photo_lbl.setPixmap(
                    pix.scaled(
                        190,
                        160,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            else:
                self.recognized_photo_lbl.setPixmap(QPixmap())
                self.recognized_photo_lbl.setText("No encrypted\nphoto stored")
        else:
            self.recognized_photo_lbl.setPixmap(QPixmap())
            self.recognized_photo_lbl.setText(
                "Unknown face" if result.detected_count > 0 else "No active\nrecognition"
            )
            self.recognized_name_lbl.setText(
                "Unknown" if result.detected_count > 0 else "Waiting..."
            )
            self.recognized_meta_lbl.setText(
                "No enrolled profile matched."
                if result.detected_count > 0
                else "Decrypted profile photo displays here when matched."
            )

    def update_system_stats(self, cpu_percent: float, ram_mb: float, dropped_frames: int) -> None:
        self.sys_tile.set_value(f"{cpu_percent:.1f}% · {ram_mb:.0f} MB")
        self.dropped_tile.set_value(str(dropped_frames))
