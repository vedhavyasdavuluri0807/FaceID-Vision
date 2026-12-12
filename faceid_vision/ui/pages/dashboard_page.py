"""Dashboard Overview Page."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from faceid_vision.ui.theme import TEXT_SECONDARY
from faceid_vision.ui.widgets import CardFrame, MetricTile


class DashboardPage(QWidget):
    """Real-time system overview displaying all telemetry, sync, and privacy indicators."""

    navigate_requested = Signal(str)
    sync_now_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Dashboard")
        title.setProperty("class", "page-title")
        subtitle = QLabel(
            "Offline-first YuNet + SFace facial recognition telemetry and encrypted sync state."
        )
        subtitle.setProperty("class", "page-subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        live_btn = QPushButton("Open Live Recognition")
        live_btn.setProperty("class", "primary-btn")
        live_btn.clicked.connect(lambda: self.navigate_requested.emit("live"))
        reg_btn = QPushButton("Register Face")
        reg_btn.setProperty("class", "secondary-btn")
        reg_btn.clicked.connect(lambda: self.navigate_requested.emit("register"))
        sync_btn = QPushButton("Sync Now")
        sync_btn.setProperty("class", "secondary-btn")
        sync_btn.clicked.connect(self.sync_now_requested.emit)
        header.addWidget(live_btn)
        header.addWidget(reg_btn)
        header.addWidget(sync_btn)
        root.addLayout(header)

        # Metric grid (required metrics)
        grid = QGridLayout()
        grid.setSpacing(12)

        self.fps_tile = MetricTile("Camera FPS", "0.0 FPS", "Target: 720p @ 30 FPS")
        self.latency_tile = MetricTile("Inference Latency", "-- ms", "YuNet + Tracker + SFace")
        self.detected_tile = MetricTile("Detected Faces", "0", "Active frame count")
        self.recognized_tile = MetricTile("Recognized Names", "None", "No auto-enrollment")
        self.cloud_tile = MetricTile("Cloud Connection", "Offline", "Publishable key + RLS")
        self.last_sync_tile = MetricTile("Last Sync Time", "Never", "Pending queue: 0")
        self.profiles_tile = MetricTile("Registered Profiles", "0", "Consented active profiles")
        self.offline_policy_tile = MetricTile("Offline Authorization", "Authorized", "24-hour default window")

        tiles = [
            self.fps_tile,
            self.latency_tile,
            self.detected_tile,
            self.recognized_tile,
            self.cloud_tile,
            self.last_sync_tile,
            self.profiles_tile,
            self.offline_policy_tile,
        ]
        for idx, tile in enumerate(tiles):
            grid.addWidget(tile, idx // 4, idx % 4)
        root.addLayout(grid)

        # Guided First-Time Setup Card
        self.onboarding_card = CardFrame()
        ob_layout = QVBoxLayout(self.onboarding_card)
        ob_layout.setContentsMargins(20, 16, 20, 16)
        ob_layout.setSpacing(8)
        ob_hdr = QHBoxLayout()
        ob_title = QLabel("Guided Setup Checklist")
        ob_title.setProperty("class", "section-title")
        self.ob_dismiss_btn = QPushButton("Hide Checklist")
        self.ob_dismiss_btn.setProperty("class", "secondary-btn")
        self.ob_dismiss_btn.clicked.connect(self.onboarding_card.hide)
        ob_hdr.addWidget(ob_title)
        ob_hdr.addStretch(1)
        ob_hdr.addWidget(self.ob_dismiss_btn)
        ob_layout.addLayout(ob_hdr)

        self.step1_label = QLabel("✓ Step 1: Local OS keystore encryption vault initialized.")
        self.step2_label = QLabel("○ Step 2: Sign in to Supabase (optional) or use local offline-first mode.")
        self.step3_label = QLabel("○ Step 3: Set a 12+ character recovery passphrase on Login / Key Vault.")
        self.step4_label = QLabel("○ Step 4: Register your first face with explicit consent on Register Face.")
        for lbl in (self.step1_label, self.step2_label, self.step3_label, self.step4_label):
            lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; border: none;")
            ob_layout.addWidget(lbl)
        root.addWidget(self.onboarding_card)

        # Architecture & Privacy Posture card
        posture_card = CardFrame()
        posture_layout = QVBoxLayout(posture_card)
        posture_layout.setContentsMargins(20, 18, 20, 18)
        posture_layout.setSpacing(10)

        p_title = QLabel("Privacy & Security Guarantees")
        p_title.setProperty("class", "section-title")
        posture_layout.addWidget(p_title)

        guarantees = [
            "• Local-first CPU inference (YuNet + SFace) — zero video frames or raw photos leave this device.",
            "• Embeddings encrypted with AES-256-GCM (unique 96-bit nonces + AAD metadata binding).",
            "• Local secrets (DEK, device identity, session) sealed under Windows DPAPI or Apple Keychain.",
            "• Explicit informed consent required before registration; instant consent withdrawal & deletion supported.",
            "• Unknown faces are labeled 'Unknown' and never automatically enrolled.",
            "• Advisory note: Facial recognition is for personalization/identification assistance, not security-grade auth.",
        ]
        for line in guarantees:
            lbl = QLabel(line)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px; border: none;")
            posture_layout.addWidget(lbl)

        root.addWidget(posture_card)
        root.addStretch(1)

    def update_metrics(
        self,
        *,
        fps: float,
        inference_ms: float,
        detected_count: int,
        recognized_names: list[str],
        cloud_status: str,
        last_sync_display: str,
        pending_queue: int,
        profile_count: int,
        offline_auth_status: str,
        offline_auth_note: str,
    ) -> None:
        self.fps_tile.set_value(f"{fps:.1f} FPS", "720p latest-frame buffer")
        self.latency_tile.set_value(
            f"{inference_ms:.1f} ms" if inference_ms > 0 else "-- ms",
            "CPU inference per processed frame",
        )
        self.detected_tile.set_value(str(detected_count), "Active tracked faces")
        self.recognized_tile.set_value(
            ", ".join(recognized_names) if recognized_names else "None",
            "Matched consented profiles",
        )
        self.cloud_tile.set_value(cloud_status, "Email/Password + RLS")
        self.last_sync_tile.set_value(last_sync_display, f"Offline queue: {pending_queue}")
        self.profiles_tile.set_value(str(profile_count), "Encrypted AES-256-GCM")
        self.offline_policy_tile.set_value(offline_auth_status, offline_auth_note)

        is_cloud = cloud_status == "Connected"
        self.step1_label.setText("✓ Step 1: Local OS keystore encryption vault initialized.")
        self.step2_label.setText(
            "✓ Step 2: Signed into Supabase cloud sync."
            if is_cloud
            else "○ Step 2: Running in offline-first mode (sign in on Login / Key Vault for cloud sync)."
        )
        self.step3_label.setText(
            "✓ Step 3: Cloud synchronization active."
            if last_sync_display != "Never"
            else "○ Step 3: Backup your 12+ character recovery passphrase on Login / Key Vault."
        )
        self.step4_label.setText(
            f"✓ Step 4: {profile_count} profile(s) registered with explicit consent."
            if profile_count > 0
            else "○ Step 4: Register your first face with explicit consent on Register Face."
        )
