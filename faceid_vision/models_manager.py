"""Download and integrity verification for official OpenCV Zoo YuNet and SFace models."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable

from faceid_vision.config import ModelSpec, SFACE_MODEL, YUNET_MODEL


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid_onnx(file_path: Path, min_bytes: int = 10_000) -> bool:
    """Check that model file exists and meets minimum expected binary size."""
    return file_path.is_file() and file_path.stat().st_size >= min_bytes


def download_model(
    spec: ModelSpec,
    models_dir: Path,
    force: bool = False,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> Path:
    """Download an official ONNX model if missing or forced."""
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.filename
    if target.exists() and not force and is_valid_onnx(target):
        if spec.sha256:
            actual = compute_sha256(target)
            if actual.lower() != spec.sha256.lower():
                raise ValueError(
                    f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}"
                )
        return target

    tmp_path = target.with_suffix(".onnx.tmp")
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "FaceID-Vision/0.1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        with open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(spec.name, downloaded, total)

    if not is_valid_onnx(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file for {spec.name} appears invalid or truncated.")

    if spec.sha256:
        actual = compute_sha256(tmp_path)
        if actual.lower() != spec.sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}"
            )

    tmp_path.replace(target)
    return target


def ensure_models(
    models_dir: Path,
    force: bool = False,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> tuple[Path, Path]:
    """Ensure both YuNet and SFace ONNX models are present locally."""
    yunet_path = download_model(YUNET_MODEL, models_dir, force=force, progress_cb=progress_cb)
    sface_path = download_model(SFACE_MODEL, models_dir, force=force, progress_cb=progress_cb)
    return yunet_path, sface_path
