"""Application Settings, Offline Policy, and Privacy Disclosure Page."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.config import AppConfig
from faceid_vision.ui.theme import TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame


class SettingsPage(QWidget):
    """Configure recognition thresholds, camera parameters, and offline authorization policy."""

    settings_saved = Signal(dict)

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(16)

        title = QLabel("Settings & Offline Policy")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Tune CPU-first YuNet/SFace thresholds, camera capture index, and offline authorization TTL."
        )
        subtitle.setProperty("class", "page-subtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        form_card = CardFrame()
        form_wrap = QVBoxLayout(form_card)
        form_wrap.setContentsMargins(20, 18, 20, 18)
        form = QFormLayout()
        form.setSpacing(12)

        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(config.camera_index)

        self.rec_threshold_spin = QDoubleSpinBox()
        self.rec_threshold_spin.setRange(0.20, 0.85)
        self.rec_threshold_spin.setSingleStep(0.02)
        self.rec_threshold_spin.setValue(config.recognition_cosine_threshold)

        self.det_threshold_spin = QDoubleSpinBox()
        self.det_threshold_spin.setRange(0.40, 0.95)
        self.det_threshold_spin.setSingleStep(0.05)
        self.det_threshold_spin.setValue(config.detection_score_threshold)

        self.embed_interval_spin = QSpinBox()
        self.embed_interval_spin.setRange(1, 15)
        self.embed_interval_spin.setValue(config.inference_embed_interval_frames)
        self.embed_interval_spin.setSuffix(" frames")

        self.offline_hours_spin = QSpinBox()
        self.offline_hours_spin.setRange(1, 720)
        self.offline_hours_spin.setValue(config.offline_policy_hours)
        self.offline_hours_spin.setSuffix(" hours")

        form.addRow("Webcam Device Index:", self.camera_index_spin)
        form.addRow("SFace Cosine Match Threshold:", self.rec_threshold_spin)
        form.addRow("YuNet Detection Confidence:", self.det_threshold_spin)
        form.addRow("Re-Embedding Interval:", self.embed_interval_spin)
        form.addRow("Offline Authorization Window:", self.offline_hours_spin)
        form_wrap.addLayout(form)

        btn_row = QHBoxLayout()
        self.save_btn = QPushButton("Apply & Save Settings")
        self.save_btn.setProperty("class", "primary-btn")
        self.feedback_label = QLabel("")
        self.feedback_label.setStyleSheet("color: #86EFAC; font-size: 12px;")
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(self.feedback_label)
        btn_row.addStretch(1)
        form_wrap.addLayout(btn_row)
        root.addWidget(form_card)

        policy_card = CardFrame()
        p_layout = QVBoxLayout(policy_card)
        p_layout.setContentsMargins(20, 16, 20, 16)
        p_layout.setSpacing(8)
        p_title = QLabel("Offline Revocation Limitations & Security Scope")
        p_title.setProperty("class", "section-title")
        p_text = QLabel(
            "• Offline Limitation: If a profile's consent is withdrawn or a device is revoked from another "
            "machine while this computer is offline, this device cannot learn of the revocation until it "
            "reconnects to Supabase or reaches the configured Offline Authorization Window above.\n"
            "• No Telemetry / No History: FaceID Vision keeps zero recognition history logs by default and "
            "sends zero telemetry.\n"
            "• Non-Authentication Notice: Do not rely on webcam facial recognition as security-grade "
            "authentication or access control."
        )
        p_text.setWordWrap(True)
        p_text.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; border: none;")
        p_layout.addWidget(p_title)
        p_layout.addWidget(p_text)
        root.addWidget(policy_card)
        root.addStretch(1)

        self.save_btn.clicked.connect(self._on_save)

    def _on_save(self) -> None:
        payload = {
            "camera_index": int(self.camera_index_spin.value()),
            "recognition_cosine_threshold": float(self.rec_threshold_spin.value()),
            "detection_score_threshold": float(self.det_threshold_spin.value()),
            "inference_embed_interval_frames": int(self.embed_interval_spin.value()),
            "offline_policy_hours": int(self.offline_hours_spin.value()),
        }
        self.settings_saved.emit(payload)
        self.feedback_label.setText("Settings saved and applied.")
