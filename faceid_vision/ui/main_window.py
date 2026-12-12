"""Main application window coordinating navigation, workers, and state."""

from __future__ import annotations

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from faceid_vision import __app_name__, __version__
from faceid_vision.cloud.supabase_client import CloudGateway
from faceid_vision.cloud.sync_engine import SyncEngine, SyncReport
from faceid_vision.config import AppConfig, SFACE_MODEL
from faceid_vision.security.keystore import LocalKeyStore
from faceid_vision.storage.database import BiometricDatabase
from faceid_vision.ui.pages import (
    DashboardPage,
    DevicesPage,
    LiveRecognitionPage,
    LoginPage,
    ProfilesPage,
    RegisterFacePage,
    SettingsPage,
    SyncPage,
)
from faceid_vision.ui.theme import APP_STYLESHEET, COBALT_BLUE, TEXT_SECONDARY
from faceid_vision.ui.widgets import StatusPill
from faceid_vision.utils import ProcessMonitor, get_platform_info
from faceid_vision.vision.pipeline import FaceRecognitionPipeline, FrameInferenceResult
from faceid_vision.workers import CameraWorker, InferenceWorker, LatestFrameBuffer, SyncWorker


class MainWindow(QMainWindow):
    """Primary desktop window for FaceID Vision."""

    def __init__(
        self,
        *,
        config: AppConfig,
        db: BiometricDatabase,
        keystore: LocalKeyStore,
        pipeline: FaceRecognitionPipeline,
        gateway: CloudGateway | None = None,
        sync_engine: SyncEngine | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.db = db
        self.keystore = keystore
        self.pipeline = pipeline
        self.gateway = gateway
        self.sync_engine = sync_engine

        self.setWindowTitle(f"{__app_name__} v{__version__}")
        self.resize(1280, 820)
        self.setMinimumSize(1040, 680)
        self.setStyleSheet(APP_STYLESHEET)

        # Runtime state
        self._latest_fps: float = 0.0
        self._latest_inference_ms: float = 0.0
        self._latest_detected: int = 0
        self._latest_names: list[str] = []
        self._active_page_key: str = "login"
        self._camera_running: bool = False
        self._process_monitor = ProcessMonitor()
        self._decrypted_photo_pixmaps: dict[str, QPixmap] = {}

        # Workers
        self.frame_buffer = LatestFrameBuffer()
        self.camera_worker = CameraWorker(
            frame_buffer=self.frame_buffer,
            camera_index=config.camera_index,
            width=config.camera_width,
            height=config.camera_height,
            target_fps=config.camera_fps,
        )
        self.inference_worker = InferenceWorker(
            frame_buffer=self.frame_buffer,
            pipeline=self.pipeline,
        )
        self.sync_worker = SyncWorker(
            sync_engine=self.sync_engine,
            auto_sync_enabled=config.auto_sync_enabled,
            interval_seconds=config.auto_sync_interval_seconds,
        )

        self._build_ui()
        self._connect_signals()
        self._load_persisted_settings()
        self._restore_saved_session()
        self._refresh_all_state()

        self.sync_worker.start()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(1000)
        self._ui_timer.timeout.connect(self._refresh_dashboard_and_sync_views)
        self._ui_timer.start()

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_layout = QHBoxLayout(root_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left navigation rail
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 20, 16, 16)
        side_layout.setSpacing(6)

        p_info = get_platform_info()
        brand_title = QLabel("FaceID Vision")
        brand_title.setObjectName("BrandTitle")
        brand_sub = QLabel(f"v{__version__} · {p_info.display_label}")
        brand_sub.setObjectName("BrandSub")
        side_layout.addWidget(brand_title)
        side_layout.addWidget(brand_sub)
        side_layout.addSpacing(14)

        self._nav_buttons: dict[str, QPushButton] = {}
        nav_items = [
            ("login", "Login / Key Vault"),
            ("dashboard", "Dashboard"),
            ("live", "Live Recognition"),
            ("register", "Register Face"),
            ("profiles", "Registered Profiles"),
            ("sync", "Cloud Synchronization"),
            ("devices", "Authorized Devices"),
            ("settings", "Settings"),
        ]
        for key, label in nav_items:
            btn = QPushButton(label)
            btn.setProperty("class", "nav-btn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate_to(k))
            self._nav_buttons[key] = btn
            side_layout.addWidget(btn)

        side_layout.addStretch(1)
        footer_note = QLabel(f"AES-256-GCM · {self.keystore.backend_name}\nNo Raw Photos Stored")
        footer_note.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        side_layout.addWidget(footer_note)
        root_layout.addWidget(sidebar)

        # Right content area: Top bar + Stacked pages
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(52)
        top_layout = QHBoxLayout(topbar)
        top_layout.setContentsMargins(24, 8, 24, 8)
        top_layout.setSpacing(12)

        self.top_summary_label = QLabel("Ready · Offline-first mode")
        self.top_summary_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        self.top_cloud_pill = StatusPill("Cloud: Offline", "neutral")
        self.top_profiles_pill = StatusPill("0 Profiles", "cobalt")

        top_layout.addWidget(self.top_summary_label)
        top_layout.addStretch(1)
        top_layout.addWidget(self.top_profiles_pill)
        top_layout.addWidget(self.top_cloud_pill)
        right_col.addWidget(topbar)

        self.stack = QStackedWidget()
        self.login_page = LoginPage()
        self.dashboard_page = DashboardPage()
        self.live_page = LiveRecognitionPage()
        self.register_page = RegisterFacePage()
        self.profiles_page = ProfilesPage()
        self.sync_page = SyncPage()
        self.devices_page = DevicesPage()
        self.settings_page = SettingsPage(self.config)

        self._pages: dict[str, QWidget] = {
            "login": self.login_page,
            "dashboard": self.dashboard_page,
            "live": self.live_page,
            "register": self.register_page,
            "profiles": self.profiles_page,
            "sync": self.sync_page,
            "devices": self.devices_page,
            "settings": self.settings_page,
        }
        for page in self._pages.values():
            self.stack.addWidget(page)

        right_col.addWidget(self.stack, 1)
        root_layout.addLayout(right_col, 1)
        self.setCentralWidget(root_widget)

        self.login_page.set_supabase_configured(self.config.has_supabase_config)
        self.devices_page.set_current_device(
            self.keystore.get_or_create_device_identity(),
            self.keystore.backend_name,
        )
        self.navigate_to("dashboard" if self.gateway and self.gateway.is_authenticated() else "login")

    def _connect_signals(self) -> None:
        # Navigation & Login
        self.dashboard_page.navigate_requested.connect(self.navigate_to)
        self.dashboard_page.sync_now_requested.connect(self.sync_worker.request_sync)
        self.login_page.continue_offline_requested.connect(lambda: self.navigate_to("dashboard"))
        self.login_page.sign_in_requested.connect(self._on_sign_in)
        self.login_page.sign_up_requested.connect(self._on_sign_up)
        self.login_page.sign_out_requested.connect(self._on_sign_out)
        self.login_page.provision_key_requested.connect(self.sync_worker.request_provision_key)
        self.login_page.restore_key_requested.connect(self.sync_worker.request_restore_key)

        # Camera & Inference
        self.live_page.start_camera_requested.connect(self.start_camera)
        self.live_page.stop_camera_requested.connect(self.stop_camera)
        self.register_page.start_camera_requested.connect(self.start_camera)
        self.register_page.capture_sample_requested.connect(self._capture_registration_sample)
        self.register_page.capture_photo_requested.connect(self._capture_registration_photo)
        self.register_page.enroll_submitted.connect(self._on_enroll_submitted)

        self.camera_worker.frame_captured.connect(self._on_camera_frame)
        self.camera_worker.camera_status.connect(self._on_camera_status)
        self.inference_worker.inference_ready.connect(self._on_inference_result)

        # Profiles, Sync, Devices, Settings
        self.profiles_page.refresh_requested.connect(self._refresh_all_state)
        self.profiles_page.withdraw_consent_requested.connect(self._on_withdraw_consent)
        self.profiles_page.delete_profile_requested.connect(self._on_delete_profile)
        self.profiles_page.replace_photo_requested.connect(self._on_replace_profile_photo)
        self.profiles_page.delete_photo_requested.connect(self._on_delete_profile_photo)

        self.sync_page.sync_now_requested.connect(self.sync_worker.request_sync)
        self.sync_page.auto_sync_changed.connect(self.sync_worker.update_auto_sync)

        self.devices_page.refresh_devices_requested.connect(self.sync_worker.request_sync)
        self.devices_page.revoke_device_requested.connect(self._on_revoke_device)

        self.settings_page.settings_saved.connect(self._on_settings_saved)

        self.sync_worker.sync_started.connect(lambda: self.sync_page.set_sync_busy(True))
        self.sync_worker.sync_finished.connect(self._on_sync_finished)
        self.sync_worker.action_completed.connect(self._on_sync_action_completed)

    def navigate_to(self, page_key: str) -> None:
        if page_key not in self._pages:
            return
        self._active_page_key = page_key
        self.stack.setCurrentWidget(self._pages[page_key])

        for key, btn in self._nav_buttons.items():
            btn.setProperty("active", "true" if key == page_key else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        # Pause inference on non-live pages to save CPU
        self.inference_worker.set_paused(page_key != "live")

    def _load_persisted_settings(self) -> None:
        saved_idx = self.db.get_setting("camera_index")
        if saved_idx is not None:
            self.config.camera_index = int(saved_idx)
            self.settings_page.camera_index_spin.setValue(self.config.camera_index)
        saved_rec = self.db.get_setting("recognition_cosine_threshold")
        if saved_rec is not None:
            self.config.recognition_cosine_threshold = float(saved_rec)
            self.settings_page.rec_threshold_spin.setValue(self.config.recognition_cosine_threshold)
        saved_det = self.db.get_setting("detection_score_threshold")
        if saved_det is not None:
            self.config.detection_score_threshold = float(saved_det)
            self.settings_page.det_threshold_spin.setValue(self.config.detection_score_threshold)
        saved_int = self.db.get_setting("inference_embed_interval_frames")
        if saved_int is not None:
            self.config.inference_embed_interval_frames = int(saved_int)
            self.settings_page.embed_interval_spin.setValue(
                self.config.inference_embed_interval_frames
            )
        saved_hrs = self.db.get_setting("offline_policy_hours")
        if saved_hrs is not None:
            self.config.offline_policy_hours = int(saved_hrs)
            self.settings_page.offline_hours_spin.setValue(self.config.offline_policy_hours)

        self.pipeline.set_thresholds(
            recognition_cosine_threshold=self.config.recognition_cosine_threshold,
            detection_score_threshold=self.config.detection_score_threshold,
            embed_interval_frames=self.config.inference_embed_interval_frames,
        )

    def _restore_saved_session(self) -> None:
        if self.gateway is None:
            return
        saved = self.keystore.load_session()
        if not saved:
            return
        try:
            restored = self.gateway.restore_session(
                saved["access_token"],
                saved["refresh_token"],
            )
            if restored:
                self.keystore.save_session(
                    {
                        "user_id": restored.user_id,
                        "email": restored.email,
                        "access_token": restored.access_token,
                        "refresh_token": restored.refresh_token,
                        "expires_at": restored.expires_at,
                    }
                )
                self.login_page.set_feedback(
                    f"Restored saved session via {self.keystore.backend_name}."
                )
        except Exception:
            self.keystore.clear_session()

    def _active_user_id(self) -> str:
        if self.gateway and self.gateway.is_authenticated():
            return self.gateway.current_user_id() or "local"
        return "local"

    def _reload_gallery(self) -> None:
        device = self.keystore.get_or_create_device_identity()
        key_id, dek = self.keystore.get_or_create_dek()
        authorized, note = self.db.is_offline_recognition_authorized(
            device_id=device.device_id,
            device_fingerprint_hash=device.device_fingerprint_hash,
            offline_policy_hours=self.config.offline_policy_hours,
        )
        uid = self.gateway.current_user_id() if (self.gateway and self.gateway.is_authenticated()) else None
        gallery = (
            self.db.load_active_recognition_gallery(dek=dek, user_id=uid, key_id=key_id)
            if authorized
            else []
        )
        mismatch_count = self.db.count_key_mismatched_embeddings(key_id=key_id, user_id=uid)
        if authorized and mismatch_count > 0:
            note = (
                f"{note} ({mismatch_count} synced sample(s) require restoring your recovery key on Login / Key Vault)."
            )
        self.pipeline.update_gallery(
            gallery,
            offline_authorized=authorized,
            authorization_note=note,
        )

        # Decrypt profile photos into memory only while offline/online authorization is valid
        pixmaps: dict[str, QPixmap] = {}
        if authorized:
            profiles = self.db.list_profiles(
                user_id=uid,
                include_deleted=False,
                include_withdrawn=False,
            )
            for prof in profiles:
                raw_img = self.db.load_decrypted_profile_photo(
                    prof.id, dek=dek, key_id=key_id
                )
                if raw_img:
                    pix = QPixmap()
                    if pix.loadFromData(raw_img):
                        pixmaps[prof.id] = pix
        self._decrypted_photo_pixmaps = pixmaps
        self.live_page.set_profile_pixmaps(pixmaps)

    def _refresh_all_state(self) -> None:
        key_id, _ = self.keystore.get_or_create_dek()
        signed_in = bool(self.gateway and self.gateway.is_authenticated())
        email = self.gateway.current_user_email() if signed_in and self.gateway else None
        self.login_page.set_auth_state(signed_in, email, key_id)

        uid = self.gateway.current_user_id() if signed_in and self.gateway else None
        self._reload_gallery()
        profiles = self.db.list_profiles(user_id=uid, include_deleted=False, include_withdrawn=True)
        self.profiles_page.set_profiles(profiles, self._decrypted_photo_pixmaps)
        self.devices_page.set_devices(self.db.list_devices(user_id=uid))
        self._refresh_dashboard_and_sync_views()

    def _refresh_dashboard_and_sync_views(self) -> None:
        signed_in = bool(self.gateway and self.gateway.is_authenticated())
        cloud_status = "Connected" if signed_in else ("Offline (Local)" if self.config.has_supabase_config else "Local Only")
        uid = self.gateway.current_user_id() if signed_in and self.gateway else None

        active_profiles = self.db.list_profiles(
            user_id=uid,
            include_deleted=False,
            include_withdrawn=True,
        )
        queue_items = self.db.get_pending_sync_queue()
        last_sync = self.db.get_sync_state("last_sync_at")
        last_sync_display = last_sync[:19].replace("T", " ") + " UTC" if last_sync else "Never"

        device = self.keystore.get_or_create_device_identity()
        offline_ok, offline_note = self.db.is_offline_recognition_authorized(
            device_id=device.device_id,
            device_fingerprint_hash=device.device_fingerprint_hash,
            offline_policy_hours=self.config.offline_policy_hours,
        )

        self.dashboard_page.update_metrics(
            fps=self._latest_fps,
            inference_ms=self._latest_inference_ms,
            detected_count=self._latest_detected,
            recognized_names=self._latest_names,
            cloud_status=cloud_status,
            last_sync_display=last_sync_display,
            pending_queue=len(queue_items),
            profile_count=len(active_profiles),
            offline_auth_status="Authorized" if offline_ok else "Expired / Revoked",
            offline_auth_note=offline_note,
        )
        self.sync_page.update_state(
            cloud_status=cloud_status,
            last_sync_display=last_sync_display,
            queue_items=queue_items,
        )

        self.top_profiles_pill.set_status(f"{len(active_profiles)} Profiles", "cobalt")
        self.top_cloud_pill.set_status(
            f"Cloud: {cloud_status}",
            "success" if signed_in else "neutral",
        )
        self.top_summary_label.setText(
            f"FPS: {self._latest_fps:.1f} · Latency: {self._latest_inference_ms:.1f} ms · "
            f"Detected: {self._latest_detected}"
        )
        stats = self._process_monitor.sample()
        self.live_page.update_system_stats(
            cpu_percent=stats.cpu_percent,
            ram_mb=stats.ram_mb,
            dropped_frames=self.frame_buffer.dropped_frames,
        )

    def start_camera(self) -> None:
        if self.camera_worker.isRunning():
            return
        self.camera_worker.set_camera_config(
            self.config.camera_index,
            self.config.camera_width,
            self.config.camera_height,
        )
        self.inference_worker.set_paused(self._active_page_key != "live")
        if not self.inference_worker.isRunning():
            self.inference_worker.start()
        self.camera_worker.start()

    def stop_camera(self) -> None:
        if self.camera_worker.isRunning():
            self.camera_worker.stop()
        if self.inference_worker.isRunning():
            self.inference_worker.stop()
        self._latest_fps = 0.0
        self._latest_inference_ms = 0.0
        self._latest_detected = 0
        self._latest_names = []

    def _on_camera_status(self, running: bool, text: str) -> None:
        self._camera_running = running
        self.live_page.set_camera_running(running, text)

    def _on_camera_frame(self, frame_bgr, fps: float) -> None:
        self._latest_fps = fps
        if self._active_page_key == "live":
            self.live_page.on_frame(frame_bgr, fps)
        elif self._active_page_key == "register":
            self.register_page.on_frame(frame_bgr)

    def _on_inference_result(self, result: FrameInferenceResult) -> None:
        self._latest_inference_ms = result.inference_ms
        self._latest_detected = result.detected_count
        self._latest_names = result.recognized_names
        if self._active_page_key == "live":
            self.live_page.on_inference(result)

    def _capture_registration_sample(self) -> None:
        latest = self.frame_buffer.peek_latest()
        if latest is None:
            self.register_page.add_captured_sample(
                ok=False,
                message="Camera is not active yet. Click 'Start Camera' first.",
            )
            return
        frame, _, _ = latest
        sample = self.pipeline.capture_registration_sample(
            frame,
            existing_embeddings=self.register_page._captured_embeddings,
        )
        self.register_page.add_captured_sample(
            ok=sample.ok,
            message=sample.message,
            embedding=sample.embedding,
            quality=sample.quality_score,
            bbox=sample.bbox,
        )

    @staticmethod
    def _encode_portrait_jpeg(
        frame_bgr,
        bbox: tuple[int, int, int, int] | None = None,
    ) -> bytes:
        """Crop portrait region (with generous padding) and encode JPEG bytes strictly in memory."""
        fh, fw = frame_bgr.shape[:2]
        crop = frame_bgr
        if bbox is not None:
            x, y, w, h = bbox
            pad_x = int(w * 0.45)
            pad_top = int(h * 0.45)
            pad_bot = int(h * 0.55)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_top)
            x2 = min(fw, x + w + pad_x)
            y2 = min(fh, y + h + pad_bot)
            if (x2 - x1) >= 64 and (y2 - y1) >= 64:
                crop = frame_bgr[y1:y2, x1:x2]

        max_dim = 512
        ch, cw = crop.shape[:2]
        if max(ch, cw) > max_dim:
            scale = max_dim / float(max(ch, cw))
            crop = cv2.resize(
                crop,
                (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Failed to encode profile photo.")
        return buf.tobytes()

    def _capture_registration_photo(self) -> None:
        latest = self.frame_buffer.peek_latest()
        if latest is None:
            self.register_page.set_captured_photo(
                False, "Camera is not active yet. Click 'Start Camera' first."
            )
            return
        frame, _, _ = latest
        detections = self.pipeline.detector.detect(frame)
        if not detections:
            self.register_page.set_captured_photo(
                False, "No face detected. Frame your face in front of the camera."
            )
            return
        if len(detections) > 1:
            self.register_page.set_captured_photo(
                False, "Multiple faces detected. Ensure only one person is in view."
            )
            return
        try:
            photo_bytes = self._encode_portrait_jpeg(frame, detections[0].bbox)
            self.register_page.set_captured_photo(
                True, "Photo preview ready (will be AES-256-GCM encrypted on save).", photo_bytes
            )
        except Exception as exc:
            self.register_page.set_captured_photo(False, str(exc))

    def _on_enroll_submitted(
        self,
        name: str,
        notes: str,
        consent_given: bool,
        embeddings: list,
        qualities: list,
        photo_bytes: bytes | None = None,
        photo_consent_given: bool = False,
    ) -> None:
        try:
            key_id, dek = self.keystore.get_or_create_dek()
            device = self.keystore.get_or_create_device_identity()
            profile = self.db.enroll_profile(
                user_id=self._active_user_id(),
                display_name=name,
                notes=notes,
                embeddings=embeddings,
                quality_scores=qualities,
                dek=dek,
                key_id=key_id,
                device_id=device.device_id,
                consent_given=consent_given,
                model_version=SFACE_MODEL.version_tag,
                photo_bytes=photo_bytes,
                photo_consent_given=photo_consent_given,
            )
            self._refresh_all_state()
            photo_msg = " + encrypted photo" if profile.photo_consent_given else ""
            self.register_page.set_save_result(
                True,
                f"Enrolled '{profile.display_name}' (UUID {profile.id}) with {profile.sample_count} encrypted samples{photo_msg}.",
            )
            if self.gateway and self.gateway.is_authenticated() and self.config.auto_sync_enabled:
                self.sync_worker.request_sync()
        except Exception as exc:
            self.register_page.set_save_result(False, str(exc))

    def _on_replace_profile_photo(self, profile_id: str) -> None:
        photo_bytes: bytes | None = None
        latest = self.frame_buffer.peek_latest()
        if latest is not None:
            frame, _, _ = latest
            detections = self.pipeline.detector.detect(frame)
            if len(detections) == 1:
                photo_bytes = self._encode_portrait_jpeg(frame, detections[0].bbox)

        if photo_bytes is None:
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select Profile Photo",
                "",
                "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
            )
            if not file_path:
                return
            img = cv2.imread(file_path)
            if img is None:
                QMessageBox.warning(self, "Invalid Image", "Could not read selected image file.")
                return
            photo_bytes = self._encode_portrait_jpeg(img, None)

        try:
            key_id, dek = self.keystore.get_or_create_dek()
            self.db.set_profile_photo(
                profile_id=profile_id,
                photo_bytes=photo_bytes,
                photo_consent_given=True,
                dek=dek,
                key_id=key_id,
            )
            self._refresh_all_state()
            if self.gateway and self.gateway.is_authenticated():
                self.sync_worker.request_sync()
        except Exception as exc:
            QMessageBox.warning(self, "Photo Update Failed", str(exc))

    def _on_delete_profile_photo(self, profile_id: str) -> None:
        self.db.delete_profile_photo(profile_id)
        self._refresh_all_state()
        if self.gateway and self.gateway.is_authenticated():
            self.sync_worker.request_sync()

    def _on_withdraw_consent(self, profile_id: str) -> None:
        self.db.withdraw_consent(profile_id)
        self._refresh_all_state()
        if self.gateway and self.gateway.is_authenticated():
            self.sync_worker.request_sync()

    def _on_delete_profile(self, profile_id: str) -> None:
        self.db.delete_profile(profile_id)
        self._refresh_all_state()
        if self.gateway and self.gateway.is_authenticated():
            self.sync_worker.request_sync()

    @staticmethod
    def _friendly_auth_error(exc: Exception) -> str:
        msg = str(exc)
        low = msg.lower()
        if "invalid login credentials" in low:
            return "Incorrect email or password. Please verify your credentials."
        if "email not confirmed" in low:
            return "Email confirmation required. Check your inbox and confirm your account first."
        if "email signups are disabled" in low:
            return "Email sign-ups are currently disabled in Supabase Authentication settings."
        if "timeout" in low or "connect" in low:
            return "Unable to reach Supabase right now. You can continue offline and sync later."
        return msg

    def _on_sign_in(self, email: str, password: str) -> None:
        if self.gateway is None:
            self.login_page.set_feedback("Supabase .env is not configured.", is_error=True)
            return
        if not email.strip() or not password:
            self.login_page.set_feedback("Enter both email and password.", is_error=True)
            return
        try:
            session = self.gateway.sign_in(email, password)
            self.keystore.save_session(
                {
                    "user_id": session.user_id,
                    "email": session.email,
                    "access_token": session.access_token,
                    "refresh_token": session.refresh_token,
                    "expires_at": session.expires_at,
                }
            )
            self.login_page.set_feedback(f"Signed in as {session.email}.")
            self._refresh_all_state()
            self.sync_worker.request_sync()
            self.navigate_to("dashboard")
        except Exception as exc:
            self.login_page.set_feedback(f"Sign in failed: {self._friendly_auth_error(exc)}", is_error=True)

    def _on_sign_up(self, email: str, password: str) -> None:
        if self.gateway is None:
            self.login_page.set_feedback("Supabase .env is not configured.", is_error=True)
            return
        if not email.strip() or len(password) < 6:
            self.login_page.set_feedback(
                "Provide a valid email and a password of at least 6 characters.", is_error=True
            )
            return
        try:
            session = self.gateway.sign_up(email, password)
            if session is None:
                self.login_page.set_feedback(
                    "Account created! Check your email to confirm, then sign in."
                )
            else:
                self.keystore.save_session(
                    {
                        "user_id": session.user_id,
                        "email": session.email,
                        "access_token": session.access_token,
                        "refresh_token": session.refresh_token,
                        "expires_at": session.expires_at,
                    }
                )
                self.login_page.set_feedback(f"Account created & signed in as {session.email}.")
                self._refresh_all_state()
                self.sync_worker.request_sync()
        except Exception as exc:
            self.login_page.set_feedback(f"Sign up failed: {self._friendly_auth_error(exc)}", is_error=True)

    def _on_sign_out(self) -> None:
        if self.gateway is not None:
            try:
                self.gateway.sign_out()
            except Exception:
                pass
        self.keystore.clear_session()
        self.login_page.set_feedback("Signed out. Local offline vault remains active.")
        self._refresh_all_state()

    def _on_sync_finished(self, report: SyncReport) -> None:
        self.sync_page.on_sync_finished(report)
        self._refresh_all_state()

    def _on_sync_action_completed(self, action: str, ok: bool, message: str) -> None:
        self.login_page.set_key_feedback(message, is_error=not ok)
        if ok and action == "restore_key":
            self._refresh_all_state()
            self.sync_worker.request_sync()

    def _on_revoke_device(self, device_id: str) -> None:
        if self.gateway is None or not self.gateway.is_authenticated():
            QMessageBox.information(self, "Sign In Required", "Sign in to revoke devices online.")
            return
        try:
            self.gateway.revoke_device(device_id)
            self.sync_worker.request_sync()
        except Exception as exc:
            QMessageBox.warning(self, "Revoke Failed", str(exc))

    def _on_settings_saved(self, payload: dict) -> None:
        camera_changed = payload["camera_index"] != self.config.camera_index
        self.config.camera_index = payload["camera_index"]
        self.config.recognition_cosine_threshold = payload["recognition_cosine_threshold"]
        self.config.detection_score_threshold = payload["detection_score_threshold"]
        self.config.inference_embed_interval_frames = payload["inference_embed_interval_frames"]
        self.config.offline_policy_hours = payload["offline_policy_hours"]

        for k, v in payload.items():
            self.db.set_setting(k, v)

        self.pipeline.set_thresholds(
            recognition_cosine_threshold=self.config.recognition_cosine_threshold,
            detection_score_threshold=self.config.detection_score_threshold,
            embed_interval_frames=self.config.inference_embed_interval_frames,
        )
        self._reload_gallery()

        if camera_changed and self._camera_running:
            self.stop_camera()
            self.start_camera()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._ui_timer.stop()
        self.stop_camera()
        self.sync_worker.stop()
        self.db.close()
        super().closeEvent(event)
