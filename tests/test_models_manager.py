"""Regression tests for SSL verification, certifi CA bundle, SHA-256 checks, and NumPy/OpenCV ABI."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import ssl
import urllib.error

import certifi
import cv2
import numpy as np
import pytest

from faceid_vision.config import ModelSpec
from faceid_vision.models_manager import (
    ModelDownloadError,
    build_ssl_context,
    download_model,
)


def test_numpy_core_multiarray_and_opencv_abi() -> None:
    # Regression test for macOS ImportError: numpy._core.multiarray failed to import
    import numpy._core.multiarray  # noqa: F401

    assert int(np.__version__.split(".")[0]) >= 2
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    assert gray.shape == (32, 32)


def test_build_ssl_context_enforces_certifi_verification(tmp_path: Path) -> None:
    ctx = build_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True
    assert Path(certifi.where()).is_file()

    with pytest.raises(ModelDownloadError, match="CA bundle not found"):
        build_ssl_context(cafile=str(tmp_path / "missing-cacert.pem"))


def test_download_model_uses_ssl_context_and_verifies_sha256(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"ONNX-MODEL-DATA-" * 1000
    good_sha = hashlib.sha256(payload).hexdigest()
    captured_contexts: list[ssl.SSLContext | None] = []

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._bio = io.BytesIO(data)
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_args) -> None:
            return None

    def _fake_urlopen(req, timeout=60, context=None):
        captured_contexts.append(context)
        return _FakeResp(payload)

    monkeypatch.setattr("faceid_vision.models_manager.urllib.request.urlopen", _fake_urlopen)

    spec = ModelSpec(
        name="TestModel",
        version_tag="test_v1",
        filename="test_model.onnx",
        url="https://example.com/test_model.onnx",
        license_name="MIT",
        sha256=good_sha,
    )
    out = download_model(spec, tmp_path)
    assert out.read_bytes() == payload
    assert len(captured_contexts) == 1
    assert isinstance(captured_contexts[0], ssl.SSLContext)
    assert captured_contexts[0].verify_mode == ssl.CERT_REQUIRED
    assert captured_contexts[0].check_hostname is True

    # Bad SHA-256 must fail and clean up .tmp file
    bad_spec = ModelSpec(
        name="TestModelBad",
        version_tag="test_v1",
        filename="test_bad.onnx",
        url="https://example.com/test_bad.onnx",
        license_name="MIT",
        sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_model(bad_spec, tmp_path)
    assert not (tmp_path / "test_bad.onnx").exists()
    assert not (tmp_path / "test_bad.onnx.tmp").exists()


def test_download_model_actionable_ssl_and_network_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    spec = ModelSpec(
        name="TestSSL",
        version_tag="v1",
        filename="ssl.onnx",
        url="https://example.com/ssl.onnx",
        license_name="MIT",
        sha256="",
    )

    def _raise_ssl(*_args, **_kwargs):
        raise ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")

    monkeypatch.setattr("faceid_vision.models_manager.urllib.request.urlopen", _raise_ssl)
    with pytest.raises(ModelDownloadError, match="certifi"):
        download_model(spec, tmp_path)
    assert not (tmp_path / "ssl.onnx.tmp").exists()

    def _raise_url_ssl(*_args, **_kwargs):
        raise urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "certificate verify failed")
        )

    monkeypatch.setattr("faceid_vision.models_manager.urllib.request.urlopen", _raise_url_ssl)
    with pytest.raises(ModelDownloadError, match="TLS certificate verification failed"):
        download_model(spec, tmp_path)

    def _raise_network(*_args, **_kwargs):
        raise urllib.error.URLError("Temporary failure in name resolution")

    monkeypatch.setattr("faceid_vision.models_manager.urllib.request.urlopen", _raise_network)
    with pytest.raises(ModelDownloadError, match="Network error downloading TestSSL"):
        download_model(spec, tmp_path)
