"""Application bootstrapper and desktop launch entry point."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from faceid_vision import __app_name__, __version__
from faceid_vision.cloud.supabase_client import SupabaseGateway
from faceid_vision.cloud.sync_engine import SyncEngine
from faceid_vision.config import AppConfig
from faceid_vision.models_manager import ensure_models
from faceid_vision.security.keystore import LocalKeyStore
from faceid_vision.storage.database import BiometricDatabase
from faceid_vision.ui.main_window import MainWindow
from faceid_vision.vision.pipeline import FaceRecognitionPipeline


def create_application(config: AppConfig | None = None) -> tuple[QApplication, MainWindow]:
    """Initialize config, models, DPAPI keystore, SQLite store, Supabase sync, and UI."""
    cfg = config or AppConfig.from_env()
    cfg.ensure_directories()
    ensure_models(cfg.models_dir)

    keystore = LocalKeyStore(cfg.keystore_dir)
    keystore.get_or_create_dek()
    keystore.get_or_create_device_identity()

    db = BiometricDatabase(cfg.db_path, photo_cache_dir=cfg.photo_cache_dir)
    pipeline = FaceRecognitionPipeline(cfg)

    gateway: SupabaseGateway | None = None
    sync_engine: SyncEngine | None = None
    if cfg.has_supabase_config:
        gateway = SupabaseGateway(
            cfg.supabase_url,
            cfg.supabase_publishable_key,
            storage_bucket=cfg.supabase_storage_bucket,
        )
        sync_engine = SyncEngine(db=db, keystore=keystore, gateway=gateway)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)

    window = MainWindow(
        config=cfg,
        db=db,
        keystore=keystore,
        pipeline=pipeline,
        gateway=gateway,
        sync_engine=sync_engine,
    )
    return app, window


def main() -> int:
    app, window = create_application()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
