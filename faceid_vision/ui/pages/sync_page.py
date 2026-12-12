"""Cloud Synchronization Page."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.cloud.sync_engine import SyncReport
from faceid_vision.storage.database import SyncQueueItem
from faceid_vision.ui.theme import TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame, MetricTile, StatusPill


class SyncPage(QWidget):
    """Manage automatic & manual encrypted Supabase sync and inspect offline change queue."""

    sync_now_requested = Signal()
    auto_sync_changed = Signal(bool, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Cloud Synchronization")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Bidirectional AES-256-GCM ciphertext sync with Supabase RLS and offline change queue."
        )
        subtitle.setProperty("class", "page-subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.status_pill = StatusPill("Idle", "neutral")
        self.sync_btn = QPushButton("Sync Now")
        self.sync_btn.setProperty("class", "primary-btn")
        header.addWidget(self.status_pill)
        header.addWidget(self.sync_btn)
        root.addLayout(header)

        metrics = QHBoxLayout()
        metrics.setSpacing(12)
        self.cloud_tile = MetricTile("Cloud Status", "Offline")
        self.last_sync_tile = MetricTile("Last Sync Time", "Never")
        self.queue_tile = MetricTile("Queued Changes", "0")
        self.model_tile = MetricTile("Model Compatibility", "sface_2021dec")
        metrics.addWidget(self.cloud_tile)
        metrics.addWidget(self.last_sync_tile)
        metrics.addWidget(self.queue_tile)
        metrics.addWidget(self.model_tile)
        root.addLayout(metrics)

        controls = CardFrame()
        c_layout = QHBoxLayout(controls)
        c_layout.setContentsMargins(16, 12, 16, 12)
        self.auto_sync_check = QCheckBox("Enable Automatic Background Synchronization")
        self.auto_sync_check.setChecked(True)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(15, 3600)
        self.interval_spin.setValue(60)
        self.interval_spin.setSuffix(" s")
        c_layout.addWidget(self.auto_sync_check)
        c_layout.addStretch(1)
        c_layout.addWidget(QLabel("Interval:"))
        c_layout.addWidget(self.interval_spin)
        root.addWidget(controls)

        self.sync_log = QLabel("Ready.")
        self.sync_log.setWordWrap(True)
        self.sync_log.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        root.addWidget(self.sync_log)

        q_label = QLabel("Pending Offline Change Queue")
        q_label.setProperty("class", "section-title")
        root.addWidget(q_label)

        self.queue_table = QTableWidget(0, 6)
        self.queue_table.setHorizontalHeaderLabels(
            ["Queue ID", "Entity Type", "Entity UUID", "Operation", "Attempts", "Last Error"]
        )
        self.queue_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.queue_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.queue_table, 1)

        self.sync_btn.clicked.connect(self.sync_now_requested.emit)
        self.auto_sync_check.toggled.connect(self._emit_auto_sync)
        self.interval_spin.valueChanged.connect(lambda _: self._emit_auto_sync())

    def _emit_auto_sync(self) -> None:
        self.auto_sync_changed.emit(
            self.auto_sync_check.isChecked(),
            int(self.interval_spin.value()),
        )

    def set_sync_busy(self, busy: bool) -> None:
        self.sync_btn.setEnabled(not busy)
        if busy:
            self.status_pill.set_status("Syncing...", "cobalt")

    def update_state(
        self,
        *,
        cloud_status: str,
        last_sync_display: str,
        queue_items: list[SyncQueueItem],
    ) -> None:
        self.cloud_tile.set_value(cloud_status)
        self.last_sync_tile.set_value(last_sync_display)
        self.queue_tile.set_value(str(len(queue_items)))

        self.queue_table.setRowCount(len(queue_items))
        for idx, item in enumerate(queue_items):
            vals = [
                str(item.id),
                item.entity_type,
                item.entity_id,
                item.operation,
                str(item.attempts),
                item.last_error or "",
            ]
            for col, val in enumerate(vals):
                self.queue_table.setItem(idx, col, QTableWidgetItem(val))

    def on_sync_finished(self, report: SyncReport) -> None:
        self.sync_btn.setEnabled(True)
        if report.ok:
            self.status_pill.set_status("Synced", "success")
            self.sync_log.setStyleSheet("color: #86EFAC; font-size: 12px;")
            self.sync_log.setText(
                f"{report.message} (Uploaded: {report.uploaded_profiles}, "
                f"Downloaded: {report.downloaded_profiles}, Deleted: {report.deleted_profiles})"
            )
            if report.incompatible_profiles:
                self.model_tile.set_value(
                    "Mismatch Detected",
                    ", ".join(report.incompatible_profiles),
                )
            else:
                self.model_tile.set_value("sface_2021dec", "All synced profiles compatible")
        else:
            self.status_pill.set_status("Attention", "warning")
            self.sync_log.setStyleSheet("color: #FCA5A5; font-size: 12px;")
            self.sync_log.setText(report.message)
