"""CLI script to download and verify official OpenCV Zoo YuNet and SFace ONNX models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faceid_vision.config import AppConfig, SFACE_MODEL, YUNET_MODEL
from faceid_vision.models_manager import compute_sha256, ensure_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official YuNet & SFace ONNX models.")
    parser.add_argument("--force", action="store_true", help="Re-download models even if present.")
    args = parser.parse_args()

    config = AppConfig.from_env()
    config.ensure_directories()

    def _progress(name: str, downloaded: int, total: int) -> None:
        if total > 0:
            pct = (downloaded / total) * 100.0
            print(f"\rDownloading {name}: {pct:5.1f}% ({downloaded}/{total} bytes)", end="", flush=True)

    yunet_path, sface_path = ensure_models(
        config.models_dir,
        force=args.force,
        progress_cb=_progress,
    )
    print()
    print(f"{YUNET_MODEL.name}: {yunet_path} (sha256={compute_sha256(yunet_path)})")
    print(f"{SFACE_MODEL.name}: {sface_path} (sha256={compute_sha256(sface_path)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
