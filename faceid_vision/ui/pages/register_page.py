"""Register Face Page with explicit biometric & separate photo consent."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.config import CONSENT_STATEMENT, PHOTO_CONSENT_STATEMENT
from faceid_vision.ui.theme import BORDER_GRAY, COBALT_BLUE, SURFACE_BG, TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame, VideoCanvasWidget


TARGET_SAMPLES = 5
SAMPLE_PROMPTS = [
    "Sample 1/5: Look straight at the camera",
    "Sample 2/5: Turn head slightly left",
    "Sample 3/5: Turn head slightly right",
    "Sample 4/5: Tilt chin slightly up",
    "Sample 5/5: Neutral natural expression",
]


class RegisterFacePage(QWidget):
    """Multi-sample facial enrollment with explicit embedding & optional photo consents."""

    start_camera_requested = Signal()
    capture_sample_requested = Signal()
    capture_photo_requested = Signal()
    enroll_submitted = Signal(str, str, bool, list, list, object, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._captured_embeddings: list[np.ndarray] = []
        self._captured_qualities: list[float] = []
        self._captured_photo_bytes: bytes | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 20, 28, 20)
        root.setSpacing(14)

        title = QLabel("Register Face")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Enroll a unique UUID-based Face ID with explicit consent and 5 facial embedding samples. "
            "Optionally capture one AES-256-GCM encrypted profile photo with separate consent."
        )
        subtitle.setProperty("class", "page-subtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        body = QHBoxLayout()
        body.setSpacing(18)

        # Left: Camera preview & sample capture controls
        cam_card = CardFrame()
        cam_layout = QVBoxLayout(cam_card)
        cam_layout.setContentsMargins(14, 14, 14, 14)
        cam_layout.setSpacing(8)

        self.preview = VideoCanvasWidget("Start camera to capture enrollment samples")
        cam_layout.addWidget(self.preview, 1)

        self.prompt_label = QLabel(SAMPLE_PROMPTS[0])
        self.prompt_label.setStyleSheet(f"color: {COBALT_BLUE}; font-weight: 600;")
        cam_layout.addWidget(self.prompt_label)

        self.guide_label = QLabel(
            "Tips: Ensure front lighting, keep only one face in frame, and turn slightly between captures."
        )
        self.guide_label.setWordWrap(True)
        self.guide_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        cam_layout.addWidget(self.guide_label)

        self.progress = QProgressBar()
        self.progress.setRange(0, TARGET_SAMPLES)
        self.progress.setValue(0)
        self.progress.setFormat("%v / %m samples captured")
        cam_layout.addWidget(self.progress)

        cam_btns = QHBoxLayout()
        self.start_cam_btn = QPushButton("Start Camera")
        self.start_cam_btn.setProperty("class", "secondary-btn")
        self.capture_btn = QPushButton("Capture Sample")
        self.capture_btn.setProperty("class", "primary-btn")
        self.clear_samples_btn = QPushButton("Reset All")
        self.clear_samples_btn.setProperty("class", "secondary-btn")
        cam_btns.addWidget(self.start_cam_btn)
        cam_btns.addWidget(self.capture_btn)
        cam_btns.addWidget(self.clear_samples_btn)
        cam_layout.addLayout(cam_btns)

        self.capture_feedback = QLabel("")
        self.capture_feedback.setWordWrap(True)
        self.capture_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        cam_layout.addWidget(self.capture_feedback)

        # Right: Profile details, optional encrypted photo, & consents
        form_card = CardFrame()
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(18, 16, 18, 16)
        form_layout.setSpacing(10)

        form_title = QLabel("Profile & Consents")
        form_title.setProperty("class", "section-title")
        form_layout.addWidget(form_title)

        form_layout.addWidget(QLabel("Full Name / Display Label *"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g. Alex Mercer")
        form_layout.addWidget(self.name_input)

        form_layout.addWidget(QLabel("Notes (Optional)"))
        self.notes_input = QTextEdit()
        self.notes_input.setPlaceholderText("Role, device context, or optional label")
        self.notes_input.setMaximumHeight(58)
        form_layout.addWidget(self.notes_input)

        # Embedding consent box
        consent_box = CardFrame()
        consent_box.setStyleSheet(
            "background-color: #111114; border: 1px solid #27272A; border-radius: 8px;"
        )
        c_layout = QVBoxLayout(consent_box)
        c_layout.setContentsMargins(10, 10, 10, 10)
        c_layout.setSpacing(6)
        consent_text = QLabel(CONSENT_STATEMENT)
        consent_text.setWordWrap(True)
        consent_text.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        self.consent_checkbox = QCheckBox("I confirm explicit informed consent for facial embeddings *")
        c_layout.addWidget(consent_text)
        c_layout.addWidget(self.consent_checkbox)
        form_layout.addWidget(consent_box)

        # Optional Profile Photo box with separate explicit consent
        photo_box = CardFrame()
        photo_box.setStyleSheet(
            f"background-color: {SURFACE_BG}; border: 1px solid {BORDER_GRAY}; border-radius: 8px;"
        )
        p_layout = QVBoxLayout(photo_box)
        p_layout.setContentsMargins(10, 10, 10, 10)
        p_layout.setSpacing(8)

        p_hdr = QLabel("Optional Encrypted Profile Photo")
        p_hdr.setStyleSheet("font-weight: 600; font-size: 12px; border: none;")
        p_layout.addWidget(p_hdr)

        photo_row = QHBoxLayout()
        self.photo_thumb = QLabel("Skipped /\nNo Photo")
        self.photo_thumb.setFixedSize(96, 96)
        self.photo_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_thumb.setStyleSheet(
            f"background-color: #09090B; border: 1px solid {BORDER_GRAY}; border-radius: 8px; color: {TEXT_SECONDARY}; font-size: 11px;"
        )

        p_right = QVBoxLayout()
        p_right.setSpacing(6)
        p_consent_lbl = QLabel(PHOTO_CONSENT_STATEMENT)
        p_consent_lbl.setWordWrap(True)
        p_consent_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px; border: none;")
        self.photo_consent_checkbox = QCheckBox("Separate explicit consent to store encrypted photo")
        p_right.addWidget(p_consent_lbl)
        p_right.addWidget(self.photo_consent_checkbox)

        p_btns = QHBoxLayout()
        self.capture_photo_btn = QPushButton("Capture Photo")
        self.capture_photo_btn.setProperty("class", "secondary-btn")
        self.retake_photo_btn = QPushButton("Retake")
        self.retake_photo_btn.setProperty("class", "secondary-btn")
        self.retake_photo_btn.hide()
        self.skip_photo_btn = QPushButton("Skip Photo")
        self.skip_photo_btn.setProperty("class", "secondary-btn")
        p_btns.addWidget(self.capture_photo_btn)
        p_btns.addWidget(self.retake_photo_btn)
        p_btns.addWidget(self.skip_photo_btn)
        p_right.addLayout(p_btns)

        photo_row.addWidget(self.photo_thumb)
        photo_row.addLayout(p_right, 1)
        p_layout.addLayout(photo_row)

        self.photo_feedback = QLabel("Optional: Check photo consent and capture, or skip.")
        self.photo_feedback.setWordWrap(True)
        self.photo_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        p_layout.addWidget(self.photo_feedback)
        form_layout.addWidget(photo_box)

        self.save_btn = QPushButton("Encrypt & Save Profile")
        self.save_btn.setProperty("class", "primary-btn")
        self.save_btn.setEnabled(False)
        form_layout.addWidget(self.save_btn)

        self.save_feedback = QLabel("")
        self.save_feedback.setWordWrap(True)
        self.save_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        form_layout.addWidget(self.save_feedback)

        self.sync_status_note = QLabel(
            "Storage status: Embeddings and optional photo encrypt locally first (AES-256-GCM) and sync when signed in."
        )
        self.sync_status_note.setWordWrap(True)
        self.sync_status_note.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        form_layout.addWidget(self.sync_status_note)

        body.addWidget(cam_card, 3)
        body.addWidget(form_card, 2)
        root.addLayout(body, 1)

        self.start_cam_btn.clicked.connect(self.start_camera_requested.emit)
        self.capture_btn.clicked.connect(self.capture_sample_requested.emit)
        self.clear_samples_btn.clicked.connect(self.reset_form)
        self.capture_photo_btn.clicked.connect(self._on_capture_photo_clicked)
        self.retake_photo_btn.clicked.connect(self._on_retake_photo_clicked)
        self.skip_photo_btn.clicked.connect(self._on_skip_photo_clicked)
        self.consent_checkbox.toggled.connect(self._refresh_save_enabled)
        self.photo_consent_checkbox.toggled.connect(self._on_photo_consent_toggled)
        self.name_input.textChanged.connect(self._refresh_save_enabled)
        self.save_btn.clicked.connect(self._on_submit)

    def on_frame(self, frame_bgr) -> None:
        self.preview.update_frame(frame_bgr)

    def _on_photo_consent_toggled(self, checked: bool) -> None:
        if not checked and self._captured_photo_bytes is not None:
            self._clear_captured_photo("Photo consent unchecked; captured photo cleared.")
        self._refresh_save_enabled()

    def _on_capture_photo_clicked(self) -> None:
        if not self.photo_consent_checkbox.isChecked():
            self.photo_feedback.setStyleSheet("color: #FCD34D; font-size: 11px; border: none;")
            self.photo_feedback.setText("Check the separate photo consent box before capturing a photo.")
            return
        self.capture_photo_requested.emit()

    def _on_retake_photo_clicked(self) -> None:
        self._clear_captured_photo("Ready to retake photo. Click 'Capture Photo'.")

    def _on_skip_photo_clicked(self) -> None:
        self.photo_consent_checkbox.setChecked(False)
        self._clear_captured_photo("Photo skipped. Only encrypted facial embeddings will be saved.")

    def _clear_captured_photo(self, message: str) -> None:
        self._captured_photo_bytes = None
        self.photo_thumb.setPixmap(QPixmap())
        self.photo_thumb.setText("Skipped /\nNo Photo")
        self.retake_photo_btn.hide()
        self.capture_photo_btn.setText("Capture Photo")
        self.photo_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        self.photo_feedback.setText(message)
        self._refresh_save_enabled()

    def set_captured_photo(self, ok: bool, message: str, photo_bytes: bytes | None = None) -> None:
        if not ok or not photo_bytes:
            self.photo_feedback.setStyleSheet("color: #FCA5A5; font-size: 11px; border: none;")
            self.photo_feedback.setText(message)
            return
        pix = QPixmap()
        if not pix.loadFromData(photo_bytes):
            self.photo_feedback.setStyleSheet("color: #FCA5A5; font-size: 11px; border: none;")
            self.photo_feedback.setText("Failed to decode captured photo preview.")
            return
        self._captured_photo_bytes = photo_bytes
        scaled = pix.scaled(
            96,
            96,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.photo_thumb.setPixmap(scaled)
        self.retake_photo_btn.show()
        self.capture_photo_btn.setText("Retake Now")
        self.photo_feedback.setStyleSheet("color: #86EFAC; font-size: 11px; border: none;")
        self.photo_feedback.setText(message)
        self._refresh_save_enabled()

    def add_captured_sample(
        self,
        *,
        ok: bool,
        message: str,
        embedding: np.ndarray | None = None,
        quality: float = 0.0,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.preview.set_highlight_bbox(bbox)
        if not ok or embedding is None:
            self.capture_feedback.setStyleSheet("color: #FCA5A5; font-size: 12px;")
            self.capture_feedback.setText(message)
            return

        if len(self._captured_embeddings) >= TARGET_SAMPLES:
            self.capture_feedback.setStyleSheet("color: #93C5FD; font-size: 12px;")
            self.capture_feedback.setText("All 5 samples already captured. Click 'Encrypt & Save Profile'.")
            return

        self._captured_embeddings.append(embedding)
        self._captured_qualities.append(quality)
        count = len(self._captured_embeddings)
        self.progress.setValue(count)
        self.capture_feedback.setStyleSheet("color: #86EFAC; font-size: 12px;")
        self.capture_feedback.setText(f"{message} (Quality score: {quality:.2f})")

        if count < TARGET_SAMPLES:
            self.prompt_label.setText(SAMPLE_PROMPTS[count])
        else:
            self.prompt_label.setText("All 5 samples ready! Confirm consent and save.")
        self._refresh_save_enabled()

    def _refresh_save_enabled(self) -> None:
        photo_valid = (
            self._captured_photo_bytes is None
            or self.photo_consent_checkbox.isChecked()
        )
        ready = (
            bool(self.name_input.text().strip())
            and self.consent_checkbox.isChecked()
            and len(self._captured_embeddings) >= 1
            and photo_valid
        )
        self.save_btn.setEnabled(ready)

    def _on_submit(self) -> None:
        photo_bytes = (
            self._captured_photo_bytes
            if self.photo_consent_checkbox.isChecked()
            else None
        )
        self.enroll_submitted.emit(
            self.name_input.text().strip(),
            self.notes_input.toPlainText().strip(),
            self.consent_checkbox.isChecked(),
            list(self._captured_embeddings),
            list(self._captured_qualities),
            photo_bytes,
            bool(photo_bytes is not None and self.photo_consent_checkbox.isChecked()),
        )

    def set_save_result(self, ok: bool, message: str) -> None:
        color = "#86EFAC" if ok else "#FCA5A5"
        self.save_feedback.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.save_feedback.setText(message)
        if ok:
            self.reset_form(keep_feedback=True)

    def reset_form(self, keep_feedback: bool = False) -> None:
        self._captured_embeddings.clear()
        self._captured_qualities.clear()
        self.progress.setValue(0)
        self.prompt_label.setText(SAMPLE_PROMPTS[0])
        self.preview.set_highlight_bbox(None)
        self.capture_feedback.setText("")
        self._clear_captured_photo("Optional: Check photo consent and capture, or skip.")
        if not keep_feedback:
            self.name_input.clear()
            self.notes_input.clear()
            self.consent_checkbox.setChecked(False)
            self.photo_consent_checkbox.setChecked(False)
            self.save_feedback.setText("")
        self._refresh_save_enabled()
