"""Reusable minimal UI components and high-DPI 720p video overlay canvas."""

from __future__ import annotations

from collections import deque
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from faceid_vision.ui.theme import (
    BORDER_GRAY,
    CARD_BG,
    COBALT_BLUE,
    DANGER_RED,
    MUTED_GRAY,
    SUCCESS_GREEN,
    TEXT_SECONDARY,
    WARNING_AMBER,
)
from faceid_vision.utils.platform_info import ui_font_family
from faceid_vision.vision.pipeline import FaceAnnotation


class CardFrame(QFrame):
    """Consistent bordered card container."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setObjectName("CardFrame")
        self.setStyleSheet(
            f"#CardFrame {{ background-color: {CARD_BG}; border: 1px solid {BORDER_GRAY}; border-radius: 10px; }}"
        )


class MetricTile(QFrame):
    """Compact telemetry/status metric card."""

    def __init__(
        self,
        label: str,
        initial_value: str = "--",
        subtitle: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("class", "metric-tile")
        self.setStyleSheet(
            f"QFrame {{ background-color: {CARD_BG}; border: 1px solid {BORDER_GRAY}; border-radius: 10px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.label_widget = QLabel(label)
        self.label_widget.setProperty("class", "metric-label")
        self.label_widget.setStyleSheet(
            f"color: {MUTED_GRAY}; font-size: 11px; font-weight: 600; border: none;"
        )

        self.value_widget = QLabel(initial_value)
        self.value_widget.setProperty("class", "metric-value")
        self.value_widget.setStyleSheet(
            "color: #FFFFFF; font-size: 20px; font-weight: 700; border: none;"
        )
        self.value_widget.setWordWrap(True)

        self.sub_widget = QLabel(subtitle)
        self.sub_widget.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        if not subtitle:
            self.sub_widget.hide()

        layout.addWidget(self.label_widget)
        layout.addWidget(self.value_widget)
        layout.addWidget(self.sub_widget)

    def set_value(self, value: str, subtitle: str | None = None) -> None:
        self.value_widget.setText(value)
        if subtitle:
            self.sub_widget.setText(subtitle)
            self.sub_widget.show()
        else:
            self.sub_widget.hide()


class StatusPill(QLabel):
    """Minimal colored status badge."""

    def __init__(self, text: str = "Offline", tone: str = "neutral", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_status(text, tone)

    def set_status(self, text: str, tone: str = "neutral") -> None:
        self.setText(text)
        palettes = {
            "cobalt": (COBALT_BLUE, "#FFFFFF"),
            "success": ("#14532D", "#86EFAC"),
            "warning": ("#451A03", "#FCD34D"),
            "danger": ("#450A0A", "#FCA5A5"),
            "neutral": ("#27272A", "#D4D4D8"),
        }
        bg, fg = palettes.get(tone, palettes["neutral"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 11px; "
            "padding: 4px 10px; font-size: 11px; font-weight: 600;"
        )


class VideoCanvasWidget(QWidget):
    """Renders live BGR frames and crisp vector face bounding boxes/labels."""

    def __init__(self, placeholder_text: str = "Camera preview inactive", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder_text
        self._image: QImage | None = None
        self._frame_w = 1280
        self._frame_h = 720
        self._annotations: list[FaceAnnotation] = []
        self._highlight_bbox: tuple[int, int, int, int] | None = None
        self._display_timestamps: deque[float] = deque(maxlen=30)
        self.display_fps: float = 0.0
        self.setMinimumSize(640, 360)

    def clear_frame(self, placeholder: str | None = None) -> None:
        self._image = None
        self._annotations = []
        self._highlight_bbox = None
        self._display_timestamps.clear()
        self.display_fps = 0.0
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def update_frame(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._image = qimg
        self._frame_w = w
        self._frame_h = h
        now = time.perf_counter()
        self._display_timestamps.append(now)
        if len(self._display_timestamps) >= 2:
            span = self._display_timestamps[-1] - self._display_timestamps[0]
            if span > 0:
                self.display_fps = (len(self._display_timestamps) - 1) / span
        self.update()

    def set_annotations(self, annotations: list[FaceAnnotation]) -> None:
        self._annotations = list(annotations)
        self.update()

    def set_highlight_bbox(self, bbox: tuple[int, int, int, int] | None) -> None:
        self._highlight_bbox = bbox
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.rect()
        painter.fillRect(rect, QColor("#050507"))

        if self._image is None:
            painter.setPen(QColor(MUTED_GRAY))
            painter.setFont(QFont(ui_font_family(), 12))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        # Aspect-ratio preserving fit
        scale = min(rect.width() / float(self._frame_w), rect.height() / float(self._frame_h))
        draw_w = self._frame_w * scale
        draw_h = self._frame_h * scale
        off_x = (rect.width() - draw_w) * 0.5
        off_y = (rect.height() - draw_h) * 0.5
        target_rect = QRectF(off_x, off_y, draw_w, draw_h)

        painter.drawImage(target_rect, self._image)

        # Draw highlight bbox (Register page)
        if self._highlight_bbox is not None:
            bx, by, bw, bh = self._highlight_bbox
            rx = off_x + bx * scale
            ry = off_y + by * scale
            rw = bw * scale
            rh = bh * scale
            pen = QPen(QColor(COBALT_BLUE), 2.5)
            painter.setPen(pen)
            painter.drawRoundedRect(QRectF(rx, ry, rw, rh), 6, 6)

        # Draw live recognition annotations
        font = QFont(ui_font_family(), 10, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()

        for ann in self._annotations:
            bx, by, bw, bh = ann.bbox
            rx = off_x + bx * scale
            ry = off_y + by * scale
            rw = bw * scale
            rh = bh * scale

            if ann.is_known:
                color = QColor(COBALT_BLUE)
                label = f"{ann.display_name} ({ann.confidence:.2f}) · #{ann.track_id}"
            elif ann.display_name == "Sync Required":
                color = QColor(WARNING_AMBER)
                label = f"Sync Required · #{ann.track_id}"
            else:
                color = QColor("#E4E4E7") if ann.display_name == "Analyzing..." else QColor(DANGER_RED)
                label = f"{ann.display_name} · #{ann.track_id}"

            pen = QPen(color, 2.2)
            painter.setPen(pen)
            painter.drawRoundedRect(QRectF(rx, ry, rw, rh), 6, 6)

            # Label pill above bounding box
            text_w = fm.horizontalAdvance(label) + 14
            text_h = fm.height() + 8
            pill_y = max(off_y + 4, ry - text_h - 4)
            pill_rect = QRectF(rx, pill_y, text_w, text_h)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(pill_rect, 4, 4)

            painter.setPen(QColor("#FFFFFF") if color != QColor("#E4E4E7") else QColor("#09090B"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)
            painter.setBrush(Qt.BrushStyle.NoBrush)
