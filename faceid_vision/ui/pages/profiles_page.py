"""Registered Profiles Management Page with encrypted photo display & management."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.config import PHOTO_CONSENT_STATEMENT
from faceid_vision.storage.database import ProfileRecord
from faceid_vision.ui.theme import BORDER_GRAY, TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame


class ProfilesPage(QWidget):
    """View enrolled UUID profiles, decrypted profile photos, withdraw consent, or delete."""

    refresh_requested = Signal()
    withdraw_consent_requested = Signal(str)
    delete_profile_requested = Signal(str)
    replace_photo_requested = Signal(str)
    delete_photo_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._profiles: list[ProfileRecord] = []
        self._photo_pixmaps: dict[str, QPixmap] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Registered Profiles")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Manage UUID-based encrypted facial profiles, optional encrypted photos, consent withdrawal, and deletion."
        )
        subtitle.setProperty("class", "page-subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Filter by name or UUID...")
        self.search_input.setFixedWidth(240)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setProperty("class", "secondary-btn")
        header.addWidget(self.search_input)
        header.addWidget(self.refresh_btn)
        root.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(16)

        # Left: Profiles Table
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Face ID (UUID)", "Samples", "Photo", "Consent", "Sync", "Created"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (2, 3, 4, 5, 6):
            self.table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        content.addWidget(self.table, 3)

        # Right: Selected Profile Photo & Detail Panel
        detail_card = CardFrame()
        detail_card.setFixedWidth(280)
        d_layout = QVBoxLayout(detail_card)
        d_layout.setContentsMargins(16, 16, 16, 16)
        d_layout.setSpacing(10)

        d_title = QLabel("Profile Photo & Details")
        d_title.setProperty("class", "section-title")
        d_layout.addWidget(d_title)

        self.detail_photo = QLabel("Select a profile")
        self.detail_photo.setFixedSize(244, 180)
        self.detail_photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_photo.setStyleSheet(
            f"background-color: #09090B; border: 1px solid {BORDER_GRAY}; border-radius: 8px; color: {TEXT_SECONDARY}; font-size: 12px;"
        )
        d_layout.addWidget(self.detail_photo)

        self.detail_name = QLabel("--")
        self.detail_name.setStyleSheet("font-size: 15px; font-weight: 700; border: none;")
        self.detail_meta = QLabel("No profile selected.")
        self.detail_meta.setWordWrap(True)
        self.detail_meta.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        d_layout.addWidget(self.detail_name)
        d_layout.addWidget(self.detail_meta)

        self.replace_photo_btn = QPushButton("Capture / Replace Photo")
        self.replace_photo_btn.setProperty("class", "primary-btn")
        self.replace_photo_btn.setEnabled(False)
        self.delete_photo_btn = QPushButton("Delete Photo")
        self.delete_photo_btn.setProperty("class", "secondary-btn")
        self.delete_photo_btn.setEnabled(False)

        d_layout.addWidget(self.replace_photo_btn)
        d_layout.addWidget(self.delete_photo_btn)
        d_layout.addStretch(1)
        content.addWidget(detail_card)
        root.addLayout(content, 1)

        actions = QHBoxLayout()
        self.count_label = QLabel("0 profiles")
        self.count_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.withdraw_btn = QPushButton("Withdraw Consent")
        self.withdraw_btn.setProperty("class", "secondary-btn")
        self.delete_btn = QPushButton("Delete Profile")
        self.delete_btn.setProperty("class", "danger-btn")
        actions.addWidget(self.count_label)
        actions.addStretch(1)
        actions.addWidget(self.withdraw_btn)
        actions.addWidget(self.delete_btn)
        root.addLayout(actions)

        self.search_input.textChanged.connect(self._render_table)
        self.table.itemSelectionChanged.connect(self._update_detail_panel)
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        self.withdraw_btn.clicked.connect(self._on_withdraw)
        self.delete_btn.clicked.connect(self._on_delete)
        self.replace_photo_btn.clicked.connect(self._on_replace_photo)
        self.delete_photo_btn.clicked.connect(self._on_delete_photo)

    def set_profiles(
        self,
        profiles: list[ProfileRecord],
        photo_pixmaps: dict[str, QPixmap] | None = None,
    ) -> None:
        self._profiles = list(profiles)
        if photo_pixmaps is not None:
            self._photo_pixmaps = dict(photo_pixmaps)
        self._render_table()
        self._update_detail_panel()

    def _photo_status_text(self, p: ProfileRecord) -> str:
        if p.photo_deleted_at is not None or not p.photo_consent_given or not p.photo_id:
            return "None"
        if p.id in self._photo_pixmaps:
            return "Encrypted"
        return "Cached/Locked"

    def _render_table(self) -> None:
        query = self.search_input.text().strip().lower()
        filtered = [
            p
            for p in self._profiles
            if not query or query in p.display_name.lower() or query in p.id.lower()
        ]
        self.table.setRowCount(len(filtered))
        for row_idx, p in enumerate(filtered):
            items = [
                QTableWidgetItem(p.display_name),
                QTableWidgetItem(p.id),
                QTableWidgetItem(str(p.sample_count)),
                QTableWidgetItem(self._photo_status_text(p)),
                QTableWidgetItem(p.consent_status.capitalize()),
                QTableWidgetItem(p.sync_status.capitalize()),
                QTableWidgetItem(p.created_at[:19].replace("T", " ")),
            ]
            items[0].setData(Qt.ItemDataRole.UserRole, p.id)
            for col_idx, item in enumerate(items):
                self.table.setItem(row_idx, col_idx, item)
        self.count_label.setText(f"{len(filtered)} profile(s) shown")

    def _selected_profile(self) -> ProfileRecord | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if not item:
            return None
        pid = str(item.data(Qt.ItemDataRole.UserRole))
        for p in self._profiles:
            if p.id == pid:
                return p
        return None

    def _update_detail_panel(self) -> None:
        p = self._selected_profile()
        if p is None:
            self.detail_name.setText("--")
            self.detail_meta.setText("Select a profile row to inspect or manage its encrypted photo.")
            self.detail_photo.setPixmap(QPixmap())
            self.detail_photo.setText("No profile selected")
            self.replace_photo_btn.setEnabled(False)
            self.delete_photo_btn.setEnabled(False)
            return

        self.detail_name.setText(p.display_name)
        has_active_photo = bool(
            p.photo_id and p.photo_consent_given and p.photo_deleted_at is None
        )
        self.detail_meta.setText(
            f"UUID: {p.id}\n"
            f"Samples: {p.sample_count} · Model: {p.model_version}\n"
            f"Consent: {p.consent_status} · Photo consent: {'Yes' if p.photo_consent_given else 'No'}"
        )

        pix = self._photo_pixmaps.get(p.id)
        if pix is not None and not pix.isNull():
            scaled = pix.scaled(
                244,
                180,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.detail_photo.setPixmap(scaled)
        else:
            self.detail_photo.setPixmap(QPixmap())
            self.detail_photo.setText(
                "Encrypted photo awaiting sync/key restore"
                if has_active_photo
                else "No profile photo stored"
            )

        can_edit = p.consent_status == "granted" and p.deleted_at is None
        self.replace_photo_btn.setEnabled(can_edit)
        self.delete_photo_btn.setEnabled(has_active_photo)

    def _on_replace_photo(self) -> None:
        p = self._selected_profile()
        if p is None:
            return
        reply = QMessageBox.question(
            self,
            "Explicit Photo Consent",
            f"Replace or add profile photo for '{p.display_name}'?\n\n{PHOTO_CONSENT_STATEMENT}",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.replace_photo_requested.emit(p.id)

    def _on_delete_photo(self) -> None:
        p = self._selected_profile()
        if p is None:
            return
        reply = QMessageBox.warning(
            self,
            "Delete Profile Photo",
            f"Delete encrypted profile photo for '{p.display_name}'?\n\n"
            "Facial recognition embeddings will remain active; the photo will be purged locally and from Supabase Storage.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.delete_photo_requested.emit(p.id)

    def _on_withdraw(self) -> None:
        p = self._selected_profile()
        if not p:
            return
        reply = QMessageBox.question(
            self,
            "Withdraw Consent",
            f"Withdraw consent for '{p.display_name}'?\n\n"
            "This immediately disables recognition locally, purges the cached photo, and queues cloud withdrawal & photo deletion.",
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.withdraw_consent_requested.emit(p.id)

    def _on_delete(self) -> None:
        p = self._selected_profile()
        if not p:
            return
        reply = QMessageBox.warning(
            self,
            "Delete Biometric Profile",
            f"Permanently delete '{p.display_name}' ({p.id})?\n\n"
            "Local encrypted embeddings and photo will be purged immediately and cloud deletion will sync.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.delete_profile_requested.emit(p.id)
