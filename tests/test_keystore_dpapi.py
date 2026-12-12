"""Tests for Windows DPAPI local secret protection and LocalKeyStore."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from faceid_vision.security.keystore import DPAPIProtector, LocalKeyStore


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI test requires Windows.")


def test_dpapi_protector_roundtrip() -> None:
    protector = DPAPIProtector()
    secret = b"faceid-vision-top-secret-dek-material"
    sealed = protector.protect(secret)
    assert sealed != secret
    assert secret not in sealed
    assert protector.unprotect(sealed) == secret


def test_local_keystore_persists_dek_session_and_device(tmp_path: Path) -> None:
    ks = LocalKeyStore(tmp_path / "keystore")
    key_id, dek = ks.get_or_create_dek()
    assert len(dek) == 32

    ks2 = LocalKeyStore(tmp_path / "keystore")
    key_id2, dek2 = ks2.get_or_create_dek()
    assert key_id2 == key_id
    assert dek2 == dek

    ks.save_session({"user_id": "u-1", "access_token": "tok-a", "refresh_token": "tok-r"})
    loaded = ks2.load_session()
    assert loaded is not None
    assert loaded["access_token"] == "tok-a"

    ks2.clear_session()
    assert ks.load_session() is None

    d1 = ks.get_or_create_device_identity()
    d2 = ks2.get_or_create_device_identity()
    assert d1.device_id == d2.device_id
    assert len(d1.device_fingerprint_hash) == 64
