"""Login & Account Provisioning Page."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.security.crypto import validate_recovery_passphrase
from faceid_vision.ui.theme import COBALT_BLUE, TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame, StatusPill


class LoginPage(QWidget):
    """Email/password authentication, offline local mode, and cross-device key recovery."""

    sign_in_requested = Signal(str, str)
    sign_up_requested = Signal(str, str)
    sign_out_requested = Signal()
    continue_offline_requested = Signal()
    restore_key_requested = Signal(str)
    provision_key_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.setSpacing(18)

        title = QLabel("Account & Biometric Key Access")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Sign in with Supabase email & password for encrypted cloud synchronization, "
            "or continue in local offline-first mode."
        )
        subtitle.setProperty("class", "page-subtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        columns = QHBoxLayout()
        columns.setSpacing(18)

        # Left card: Supabase Auth
        auth_card = CardFrame()
        auth_layout = QVBoxLayout(auth_card)
        auth_layout.setContentsMargins(20, 20, 20, 20)
        auth_layout.setSpacing(12)

        header_row = QHBoxLayout()
        auth_title = QLabel("Supabase Authentication")
        auth_title.setProperty("class", "section-title")
        self.auth_pill = StatusPill("Signed Out", "neutral")
        header_row.addWidget(auth_title)
        header_row.addStretch(1)
        header_row.addWidget(self.auth_pill)
        auth_layout.addLayout(header_row)

        self.config_hint = QLabel("")
        self.config_hint.setWordWrap(True)
        self.config_hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        auth_layout.addWidget(self.config_hint)

        self.email_input = QLineEdit()
        self.email_input.setPlaceholderText("Email address")
        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("Password")
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)

        auth_layout.addWidget(QLabel("Email"))
        auth_layout.addWidget(self.email_input)
        auth_layout.addWidget(QLabel("Password"))
        auth_layout.addWidget(self.password_input)

        btn_row = QHBoxLayout()
        self.sign_in_btn = QPushButton("Sign In")
        self.sign_in_btn.setProperty("class", "primary-btn")
        self.sign_up_btn = QPushButton("Create Account")
        self.sign_up_btn.setProperty("class", "secondary-btn")
        self.sign_out_btn = QPushButton("Sign Out")
        self.sign_out_btn.setProperty("class", "danger-btn")
        self.sign_out_btn.hide()
        btn_row.addWidget(self.sign_in_btn)
        btn_row.addWidget(self.sign_up_btn)
        btn_row.addWidget(self.sign_out_btn)
        auth_layout.addLayout(btn_row)

        self.offline_btn = QPushButton("Continue Offline (Local Keystore)")
        self.offline_btn.setProperty("class", "secondary-btn")
        auth_layout.addWidget(self.offline_btn)

        self.auth_feedback = QLabel("")
        self.auth_feedback.setWordWrap(True)
        self.auth_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        auth_layout.addWidget(self.auth_feedback)
        auth_layout.addStretch(1)

        # Right card: Cross-Device Key Recovery / Provisioning
        key_card = CardFrame()
        key_layout = QVBoxLayout(key_card)
        key_layout.setContentsMargins(20, 20, 20, 20)
        key_layout.setSpacing(12)

        key_title = QLabel("Cross-Device Encryption Key (AES-256-GCM)")
        key_title.setProperty("class", "section-title")
        key_desc = QLabel(
            "Your local Data Encryption Key (DEK) is sealed with your OS keystore (Windows DPAPI or Apple Keychain). "
            "To restore profiles on a new device, wrap or unwrap your DEK using a recovery passphrase "
            "(zero-knowledge to Supabase)."
        )
        key_desc.setWordWrap(True)
        key_desc.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")

        self.key_id_label = QLabel("Active Local Key ID: --")
        self.key_id_label.setStyleSheet(f"color: {COBALT_BLUE}; font-weight: 600;")

        self.recovery_input = QLineEdit()
        self.recovery_input.setPlaceholderText(
            "Recovery passphrase (12+ chars, upper/lower/digit/symbol)"
        )
        self.recovery_input.setEchoMode(QLineEdit.EchoMode.Password)

        self.strength_label = QLabel(
            "Passphrase rule: 12+ characters with at least 3 of uppercase, lowercase, number, symbol."
        )
        self.strength_label.setWordWrap(True)
        self.strength_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")

        key_btns = QHBoxLayout()
        self.provision_btn = QPushButton("Backup Key to Vault")
        self.provision_btn.setProperty("class", "primary-btn")
        self.restore_btn = QPushButton("Restore Key from Vault")
        self.restore_btn.setProperty("class", "secondary-btn")
        key_btns.addWidget(self.provision_btn)
        key_btns.addWidget(self.restore_btn)

        self.key_feedback = QLabel("")
        self.key_feedback.setWordWrap(True)
        self.key_feedback.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")

        disclaimer = QFrame()
        disclaimer.setStyleSheet(
            "background-color: #111114; border: 1px solid #27272A; border-radius: 8px;"
        )
        disc_layout = QVBoxLayout(disclaimer)
        disc_layout.setContentsMargins(12, 10, 12, 10)
        disc_label = QLabel(
            "Privacy Notice: FaceID Vision stores encrypted mathematical embeddings only—never raw "
            "photographs. Facial recognition is not security-grade authentication."
        )
        disc_label.setWordWrap(True)
        disc_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px; border: none;")
        disc_layout.addWidget(disc_label)

        key_layout.addWidget(key_title)
        key_layout.addWidget(key_desc)
        key_layout.addWidget(self.key_id_label)
        key_layout.addWidget(self.recovery_input)
        key_layout.addWidget(self.strength_label)
        key_layout.addLayout(key_btns)
        key_layout.addWidget(self.key_feedback)
        key_layout.addStretch(1)
        key_layout.addWidget(disclaimer)

        columns.addWidget(auth_card, 1)
        columns.addWidget(key_card, 1)
        root.addLayout(columns, 1)

        self.sign_in_btn.clicked.connect(
            lambda: self.sign_in_requested.emit(self.email_input.text(), self.password_input.text())
        )
        self.sign_up_btn.clicked.connect(
            lambda: self.sign_up_requested.emit(self.email_input.text(), self.password_input.text())
        )
        self.sign_out_btn.clicked.connect(self.sign_out_requested.emit)
        self.offline_btn.clicked.connect(self.continue_offline_requested.emit)
        self.recovery_input.textChanged.connect(self._on_passphrase_changed)
        self.provision_btn.clicked.connect(
            lambda: self.provision_key_requested.emit(self.recovery_input.text())
        )
        self.restore_btn.clicked.connect(
            lambda: self.restore_key_requested.emit(self.recovery_input.text())
        )

    def _on_passphrase_changed(self, text: str) -> None:
        if not text:
            self.strength_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
            self.strength_label.setText(
                "Passphrase rule: 12+ characters with at least 3 of uppercase, lowercase, number, symbol."
            )
            return
        ok, msg = validate_recovery_passphrase(text)
        color = "#86EFAC" if ok else "#FCD34D"
        self.strength_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.strength_label.setText(msg)

    def set_supabase_configured(self, configured: bool) -> None:
        if configured:
            self.config_hint.setText("Supabase .env configuration loaded (publishable key, RLS active).")
        else:
            self.config_hint.setText(
                "No .env Supabase URL/key found. Cloud sign-in is disabled until .env is configured; "
                "local offline recognition remains fully available."
            )
        self.sign_in_btn.setEnabled(configured)
        self.sign_up_btn.setEnabled(configured)
        self.provision_btn.setEnabled(configured)
        self.restore_btn.setEnabled(configured)

    def set_auth_state(self, signed_in: bool, email: str | None, key_id: str) -> None:
        self.key_id_label.setText(f"Active Local Key ID: {key_id}")
        if signed_in:
            self.auth_pill.set_status(f"Signed In: {email or 'Authenticated'}", "success")
            self.sign_out_btn.show()
            self.sign_in_btn.hide()
            self.sign_up_btn.hide()
        else:
            self.auth_pill.set_status("Offline / Signed Out", "neutral")
            self.sign_out_btn.hide()
            self.sign_in_btn.show()
            self.sign_up_btn.show()

    def set_feedback(self, message: str, is_error: bool = False) -> None:
        color = "#FCA5A5" if is_error else "#93C5FD"
        self.auth_feedback.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.auth_feedback.setText(message)

    def set_key_feedback(self, message: str, is_error: bool = False) -> None:
        color = "#FCA5A5" if is_error else "#86EFAC"
        self.key_feedback.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.key_feedback.setText(message)
