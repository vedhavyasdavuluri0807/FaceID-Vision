"""PySide6 UI smoke tests verifying all 8 pages instantiate and operate cleanly."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from faceid_vision.config import PROJECT_ROOT, AppConfig
from faceid_vision.security.keystore import LocalKeyStore
from faceid_vision.storage.database import BiometricDatabase
from faceid_vision.ui.main_window import MainWindow
from faceid_vision.vision.pipeline import FaceRecognitionPipeline


def test_main_window_all_pages_and_profile_flow(qtbot, tmp_path: Path) -> None:
    cfg = AppConfig.from_env(base_dir=PROJECT_ROOT)
    cfg.data_dir = tmp_path
    cfg.keystore_dir = tmp_path / "keystore"
    cfg.db_path = tmp_path / "test.db"
    cfg.supabase_url = ""
    cfg.supabase_publishable_key = ""
    cfg.ensure_directories()

    ks = LocalKeyStore(cfg.keystore_dir)
    ks.get_or_create_dek()
    ks.get_or_create_device_identity()
    db = BiometricDatabase(cfg.db_path)
    pipeline = FaceRecognitionPipeline(cfg)

    window = MainWindow(
        config=cfg,
        db=db,
        keystore=ks,
        pipeline=pipeline,
        gateway=None,
        sync_engine=None,
    )
    qtbot.addWidget(window)

    # Verify all 8 required pages exist and navigate cleanly
    expected_pages = [
        "login",
        "dashboard",
        "live",
        "register",
        "profiles",
        "sync",
        "devices",
        "settings",
    ]
    assert list(window._pages.keys()) == expected_pages
    for page_key in expected_pages:
        window.navigate_to(page_key)
        assert window.stack.currentWidget() is window._pages[page_key]

    # Enroll via Register page signal with optional encrypted photo and verify Profiles table updates
    emb = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    img = np.full((120, 120, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    photo_bytes = buf.tobytes()

    window.register_page.photo_consent_checkbox.setChecked(True)
    window.register_page.set_captured_photo(True, "Captured", photo_bytes)
    assert window.register_page._captured_photo_bytes == photo_bytes
    window.register_page._on_skip_photo_clicked()
    assert window.register_page._captured_photo_bytes is None

    window._on_enroll_submitted(
        "UI Test Person",
        "Smoke test",
        True,
        [emb],
        [0.95],
        photo_bytes,
        True,
    )
    assert window.profiles_page.table.rowCount() == 1
    assert window.profiles_page.table.item(0, 0).text() == "UI Test Person"
    assert window.profiles_page.table.item(0, 3).text() == "Encrypted"

    window.close()
