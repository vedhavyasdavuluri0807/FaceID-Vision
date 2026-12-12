"""Download and integrity verification for official OpenCV Zoo YuNet and SFace models."""

from __future__ import annotations

import hashlib
from pathlib import Path
import ssl
from typing import Callable
import urllib.error
import urllib.request

import certifi

from faceid_vision.config import ModelSpec, SFACE_MODEL, YUNET_MODEL


class ModelDownloadError(RuntimeError):
    """Actionable error raised when downloading or verifying a vision model fails."""


def build_ssl_context(cafile: str | None = None) -> ssl.SSLContext:
    """Build a strict TLS verification context backed by certifi CA certificates."""
    ca_path = cafile or certifi.where()
    if not ca_path or not Path(ca_path).is_file():
        raise ModelDownloadError(
            f"TLS CA bundle not found at '{ca_path}'. Reinstall dependencies with 'pip install --upgrade certifi'."
        )
    ctx = ssl.create_default_context(cafile=ca_path)
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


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
    ssl_context: ssl.SSLContext | None = None,
) -> Path:
    """Download an official ONNX model over verified HTTPS if missing or forced."""
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / spec.filename
    if target.exists() and not force and is_valid_onnx(target):
        if spec.sha256:
            actual = compute_sha256(target)
            if actual.lower() != spec.sha256.lower():
                raise ValueError(
                    f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}. "
                    "Re-run scripts/download_models.py --force to re-fetch the verified file."
                )
        return target

    tmp_path = target.with_suffix(".onnx.tmp")
    ctx = ssl_context or build_ssl_context()
    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "FaceID-Vision/0.1.2"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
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
    except ssl.SSLCertVerificationError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"TLS certificate verification failed while downloading {spec.name} ({spec.url}): {exc}. "
            f"CA bundle checked: '{certifi.where()}'. Ensure system clock is accurate and run "
            "'pip install --upgrade certifi' (on macOS python.org builds you may also run 'Install Certificates.command')."
        ) from exc
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"HTTP {exc.code} while downloading {spec.name} from {spec.url}: {exc.reason}. "
            "Check internet connectivity or try again shortly."
        ) from exc
    except urllib.error.URLError as exc:
        tmp_path.unlink(missing_ok=True)
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLCertVerificationError):
            raise ModelDownloadError(
                f"TLS certificate verification failed while downloading {spec.name} ({spec.url}): {reason}. "
                f"CA bundle checked: '{certifi.where()}'. Ensure system clock is accurate and run "
                "'pip install --upgrade certifi'."
            ) from exc
        raise ModelDownloadError(
            f"Network error downloading {spec.name} from {spec.url}: {reason}. "
            "Verify your internet connection or proxy settings and re-run scripts/download_models.py."
        ) from exc
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if not is_valid_onnx(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Downloaded file for {spec.name} appears invalid or truncated. "
            "Re-run scripts/download_models.py --force."
        )

    if spec.sha256:
        actual = compute_sha256(tmp_path)
        if actual.lower() != spec.sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"Checksum mismatch for {spec.filename}: expected {spec.sha256}, got {actual}. "
                "Download may be corrupted; retry scripts/download_models.py --force."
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
