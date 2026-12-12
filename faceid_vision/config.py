"""Application configuration and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

from faceid_vision.utils.platform_info import default_app_data_dir, get_platform_info


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_environment(env_path: Path | None = None) -> Path | None:
    """Load environment variables from .env if present without overriding explicit env vars."""
    candidate = env_path or (PROJECT_ROOT / ".env")
    if candidate.exists():
        load_dotenv(dotenv_path=candidate, override=False)
        return candidate
    return None


@dataclass(slots=True)
class ModelSpec:
    """Specification for an ONNX vision model."""

    name: str
    version_tag: str
    filename: str
    url: str
    license_name: str
    sha256: str = ""


YUNET_MODEL = ModelSpec(
    name="YuNet",
    version_tag="yunet_2023mar",
    filename="face_detection_yunet_2023mar.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    license_name="MIT",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)

SFACE_MODEL = ModelSpec(
    name="SFace",
    version_tag="sface_2021dec",
    filename="face_recognition_sface_2021dec.onnx",
    url="https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    license_name="Apache-2.0",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)

COMPATIBLE_RECOGNITION_MODELS: tuple[str, ...] = ("sface_2021dec",)
CONSENT_POLICY_VERSION = "1.0.0"
CONSENT_STATEMENT = (
    "I explicitly consent to generating and storing encrypted mathematical facial "
    "embeddings (no raw photographs) for local and authorized cross-device recognition. "
    "I understand facial recognition in FaceID Vision is not security-grade authentication, "
    "and I may withdraw consent or delete this profile at any time."
)
PHOTO_CONSENT_POLICY_VERSION = "1.0.0"
PHOTO_CONSENT_STATEMENT = (
    "I separately and explicitly consent to capturing, AES-256-GCM encrypting, and storing "
    "one profile photograph locally and in the private cloud storage bucket for profile display. "
    "I can replace or delete this photo at any time without affecting facial recognition."
)


@dataclass(slots=True)
class AppConfig:
    """Centralized application runtime configuration."""

    base_dir: Path = field(default_factory=lambda: PROJECT_ROOT)
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    keystore_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "keystore")
    photo_cache_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "photo_cache")

    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "faceid_vision.db")

    supabase_url: str = ""
    supabase_publishable_key: str = ""
    supabase_storage_bucket: str = "FaceID-Visionimages"

    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    # Recognition & detection thresholds
    detection_score_threshold: float = 0.75
    detection_nms_threshold: float = 0.30
    recognition_cosine_threshold: float = 0.38
    inference_embed_interval_frames: int = 3
    tracker_max_age_frames: int = 12
    tracker_iou_threshold: float = 0.25

    # Offline authorization & sync settings
    offline_policy_hours: int = 24  # 24-hour default offline window
    auto_sync_enabled: bool = True
    auto_sync_interval_seconds: int = 60

    # Privacy defaults
    store_recognition_history: bool = False

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.models_dir = Path(self.models_dir)
        self.keystore_dir = Path(self.keystore_dir)
        self.photo_cache_dir = Path(self.photo_cache_dir)
        self.db_path = Path(self.db_path)

    def ensure_directories(self) -> None:
        """Create required local runtime directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.keystore_dir.mkdir(parents=True, exist_ok=True)
        self.photo_cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def yunet_path(self) -> Path:
        return self.models_dir / YUNET_MODEL.filename

    @property
    def sface_path(self) -> Path:
        return self.models_dir / SFACE_MODEL.filename

    @property
    def has_supabase_config(self) -> bool:
        return bool(self.supabase_url.strip() and self.supabase_publishable_key.strip())

    @classmethod
    def from_env(cls, env_path: Path | None = None, base_dir: Path | None = None) -> "AppConfig":
        """Build AppConfig by loading .env and environment variables."""
        load_environment(env_path)
        root = Path(base_dir) if base_dir else PROJECT_ROOT
        p_info = get_platform_info()
        default_data = default_app_data_dir(root, platform_info=p_info)
        data_dir = Path(os.getenv("FACEID_DATA_DIR", str(default_data)))
        models_dir = Path(os.getenv("FACEID_MODELS_DIR", str(root / "models")))

        supabase_url = os.getenv("SUPABASE_URL", "").strip()
        # Accept SUPABASE_PUBLISHABLE_KEY (preferred) or SUPABASE_ANON_KEY
        supabase_key = (
            os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
            or os.getenv("SUPABASE_ANON_KEY", "").strip()
        )
        storage_bucket = os.getenv("SUPABASE_STORAGE_BUCKET", "FaceID-Visionimages").strip()

        return cls(
            base_dir=root,
            data_dir=data_dir,
            models_dir=models_dir,
            keystore_dir=data_dir / "keystore",
            photo_cache_dir=data_dir / "photo_cache",
            db_path=data_dir / "faceid_vision.db",
            supabase_url=supabase_url,
            supabase_publishable_key=supabase_key,
            supabase_storage_bucket=storage_bucket or "FaceID-Visionimages",
            camera_index=int(os.getenv("FACEID_CAMERA_INDEX", "0")),
            offline_policy_hours=int(os.getenv("FACEID_OFFLINE_POLICY_HOURS", "24")),
        )
