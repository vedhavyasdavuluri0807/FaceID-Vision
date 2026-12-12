"""Authorized Devices Management Page."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.security.keystore import DeviceIdentity
from faceid_vision.storage.database import DeviceRecord
from faceid_vision.ui.theme import COBALT_BLUE, TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame


class DevicesPage(QWidget):
    """Displays registered devices for the account and supports revoking device authorization."""

    refresh_devices_requested = Signal()
    revoke_device_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current_device_id = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Authorized Devices")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Devices registered to decrypt and synchronize your encrypted facial profiles."
        )
        subtitle.setProperty("class", "page-subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.refresh_btn = QPushButton("Refresh Devices")
        self.refresh_btn.setProperty("class", "secondary-btn")
        header.addWidget(self.refresh_btn)
        root.addLayout(header)

        this_card = CardFrame()
        t_layout = QVBoxLayout(this_card)
        t_layout.setContentsMargins(16, 14, 16, 14)
        t_layout.setSpacing(4)
        t_title = QLabel("This Device (OS Keystore Sealed)")
        t_title.setProperty("class", "section-title")
        self._this_title_label = t_title
        self.this_device_label = QLabel("")
        self.this_device_label.setStyleSheet(f"color: {COBALT_BLUE}; font-size: 12px;")
        self.this_fp_label = QLabel("")
        self.this_fp_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        t_layout.addWidget(t_title)
        t_layout.addWidget(self.this_device_label)
        t_layout.addWidget(self.this_fp_label)
        root.addWidget(this_card)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Device Name", "Device UUID", "Platform", "Version", "Status", "Last Seen"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 1)

        footer = QHBoxLayout()
        note = QLabel(
            "Note: Revoking a device prevents future cloud sync immediately; offline recognition stops "
            "once the device checks in or its offline policy window expires."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.revoke_btn = QPushButton("Revoke Selected Device")
        self.revoke_btn.setProperty("class", "danger-btn")
        footer.addWidget(note, 1)
        footer.addWidget(self.revoke_btn)
        root.addLayout(footer)

        self.refresh_btn.clicked.connect(self.refresh_devices_requested.emit)
        self.revoke_btn.clicked.connect(self._on_revoke)

    def set_current_device(
        self,
        identity: DeviceIdentity,
        backend_name: str = "OS Keystore",
    ) -> None:
        self._current_device_id = identity.device_id
        self._this_title_label.setText(f"This Device ({backend_name} Sealed)")
        self.this_device_label.setText(
            f"{identity.device_name} · {identity.platform_name} · ID {identity.device_id}"
        )
        self.this_fp_label.setText(f"Fingerprint SHA-256: {identity.device_fingerprint_hash[:32]}...")

    def set_devices(self, devices: list[DeviceRecord]) -> None:
        self.table.setRowCount(len(devices))
        for idx, d in enumerate(devices):
            name = f"{d.device_name} (This PC)" if d.id == self._current_device_id else d.device_name
            status = "Authorized" if d.is_authorized else "Revoked"
            items = [
                QTableWidgetItem(name),
                QTableWidgetItem(d.id),
                QTableWidgetItem(d.platform),
                QTableWidgetItem(d.app_version),
                QTableWidgetItem(status),
                QTableWidgetItem(d.last_seen_at[:19].replace("T", " ")),
            ]
            items[0].setData(Qt.ItemDataRole.UserRole, d.id)
            for col, item in enumerate(items):
                self.table.setItem(idx, col, item)

    def _on_revoke(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        item = self.table.item(row, 0)
        if not item:
            return
        did = str(item.data(Qt.ItemDataRole.UserRole))
        reply = QMessageBox.warning(
            self,
            "Revoke Device",
            f"Revoke authorization for '{item.text()}'?\n"
            "That device will be blocked from syncing encrypted biometric data.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.revoke_device_requested.emit(did)
