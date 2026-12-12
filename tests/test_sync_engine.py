"""Tests for encrypted Supabase synchronization, RLS isolation, and cross-device restore."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from faceid_vision.cloud.supabase_client import AuthSession
from faceid_vision.cloud.sync_engine import (
    SyncEngine,
    verify_embedding_record_encrypted,
    verify_photo_blob_encrypted,
)
from faceid_vision.config import SFACE_MODEL
from faceid_vision.security.crypto import WrappedKeyEnvelope
from faceid_vision.security.keystore import DPAPIProtector, DeviceIdentity, LocalKeyStore
from faceid_vision.storage.database import BiometricDatabase, EncryptedEmbeddingRecord
import pytest


class _InMemoryCloudBackend:
    """Shared in-memory Supabase table store enforcing user_id RLS per authenticated user."""

    def __init__(self) -> None:
        self.profiles: dict[str, dict[str, Any]] = {}
        self.embeddings: dict[str, dict[str, Any]] = {}
        self.consents: dict[str, dict[str, Any]] = {}
        self.devices: dict[str, dict[str, Any]] = {}
        self.key_vaults: dict[str, WrappedKeyEnvelope] = {}
        self.sync_meta: dict[tuple[str, str], dict[str, Any]] = {}
        self.storage_objects: dict[str, bytes] = {}


class _FakeCloudGateway:
    def __init__(self, backend: _InMemoryCloudBackend, user_id: str, email: str) -> None:
        self.backend = backend
        self._user_id = user_id
        self._email = email
        self._authed = True

    def is_authenticated(self) -> bool:
        return self._authed

    def current_user_id(self) -> str | None:
        return self._user_id if self._authed else None

    def current_user_email(self) -> str | None:
        return self._email if self._authed else None

    def sign_in(self, email: str, password: str) -> AuthSession:
        self._authed = True
        return AuthSession(self._user_id, email, "a", "r")

    def sign_up(self, email: str, password: str) -> AuthSession | None:
        return self.sign_in(email, password)

    def restore_session(self, access_token: str, refresh_token: str) -> AuthSession | None:
        return self.sign_in(self._email, "")

    def sign_out(self) -> None:
        self._authed = False

    def set_device_context(self, device: DeviceIdentity) -> None:
        return None

    def upsert_device(self, device: DeviceIdentity, app_version: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        existing = self.backend.devices.get(device.device_id)
        if existing:
            existing["last_seen_at"] = now
            return existing
        row = {
            "id": device.device_id,
            "user_id": self._user_id,
            "device_name": device.device_name,
            "device_fingerprint_hash": device.device_fingerprint_hash,
            "platform": device.platform_name,
            "app_version": app_version,
            "is_authorized": True,
            "revoked_at": None,
            "last_seen_at": now,
            "created_at": now,
            "updated_at": now,
        }
        self.backend.devices[device.device_id] = row
        return row

    def list_devices(self) -> list[dict[str, Any]]:
        return [d for d in self.backend.devices.values() if d["user_id"] == self._user_id]

    def revoke_device(self, device_id: str) -> None:
        d = self.backend.devices.get(device_id)
        if d and d["user_id"] == self._user_id:
            d["is_authorized"] = False
            d["revoked_at"] = datetime.now(timezone.utc).isoformat()

    def fetch_key_vault(self) -> WrappedKeyEnvelope | None:
        return self.backend.key_vaults.get(self._user_id)

    def upsert_key_vault(self, envelope: WrappedKeyEnvelope) -> None:
        self.backend.key_vaults[self._user_id] = envelope

    def upsert_profile(self, row: dict[str, Any]) -> None:
        assert row["user_id"] == self._user_id
        self.backend.profiles[row["id"]] = dict(row)

    def upsert_embeddings(self, rows: list[dict[str, Any]]) -> None:
        for r in rows:
            assert r["user_id"] == self._user_id
            # Simulate unique (profile_id, embedding_hash) duplicate prevention
            for existing in self.backend.embeddings.values():
                if (
                    existing["id"] != r["id"]
                    and existing["profile_id"] == r["profile_id"]
                    and existing["embedding_hash"] == r["embedding_hash"]
                ):
                    raise ValueError("Duplicate embedding_hash")
            self.backend.embeddings[r["id"]] = dict(r)

    def upsert_consents(self, rows: list[dict[str, Any]]) -> None:
        for r in rows:
            assert r["user_id"] == self._user_id
            self.backend.consents[r["id"]] = dict(r)

    def soft_delete_profile(self, profile_id: str, deleted_at: str) -> None:
        for eid in [k for k, v in self.backend.embeddings.items() if v["profile_id"] == profile_id]:
            del self.backend.embeddings[eid]
        if profile_id in self.backend.profiles and self.backend.profiles[profile_id]["user_id"] == self._user_id:
            self.backend.profiles[profile_id]["deleted_at"] = deleted_at
            self.backend.profiles[profile_id]["is_active"] = False
            self.backend.profiles[profile_id]["consent_status"] = "withdrawn"

    def fetch_profiles(self) -> list[dict[str, Any]]:
        return [p for p in self.backend.profiles.values() if p["user_id"] == self._user_id]

    def fetch_embeddings(self) -> list[dict[str, Any]]:
        return [e for e in self.backend.embeddings.values() if e["user_id"] == self._user_id]

    def fetch_consents(self) -> list[dict[str, Any]]:
        return [c for c in self.backend.consents.values() if c["user_id"] == self._user_id]

    def upsert_sync_metadata(
        self,
        *,
        device_id: str,
        model_version: str,
        sync_status: str,
        last_error: str | None = None,
    ) -> None:
        self.backend.sync_meta[(self._user_id, device_id)] = {
            "device_id": device_id,
            "model_version": model_version,
            "sync_status": sync_status,
            "last_error": last_error,
        }

    def upload_encrypted_photo(self, storage_path: str, ciphertext_bytes: bytes) -> None:
        assert storage_path.startswith(f"{self._user_id}/")
        self.backend.storage_objects[storage_path] = bytes(ciphertext_bytes)

    def download_encrypted_photo(self, storage_path: str) -> bytes:
        assert storage_path.startswith(f"{self._user_id}/")
        if storage_path not in self.backend.storage_objects:
            raise FileNotFoundError(storage_path)
        return self.backend.storage_objects[storage_path]

    def delete_encrypted_photo(self, storage_path: str) -> None:
        assert storage_path.startswith(f"{self._user_id}/")
        self.backend.storage_objects.pop(storage_path, None)

    def list_user_photos(self, folder: str) -> list[dict[str, Any]]:
        prefix = f"{folder.rstrip('/')}/"
        return [
            {"name": k[len(prefix):]}
            for k in self.backend.storage_objects
            if k.startswith(prefix)
        ]


def test_cross_device_encrypted_sync_restoration_and_deletion(tmp_path: Path) -> None:
    backend = _InMemoryCloudBackend()
    uid = "user-1234"
    passphrase = "Cross-Device-Key-Secret-2026"

    # Device A setup
    ks_a = LocalKeyStore(tmp_path / "dev_a_ks", protector=DPAPIProtector())
    key_id_a, dek_a = ks_a.get_or_create_dek()
    dev_a = ks_a.get_or_create_device_identity()
    db_a = BiometricDatabase(tmp_path / "dev_a.db")
    gw_a = _FakeCloudGateway(backend, uid, "owner@example.com")
    sync_a = SyncEngine(db=db_a, keystore=ks_a, gateway=gw_a)

    # Enroll offline first ('local'), then sync & provision key vault
    vec = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    profile = db_a.enroll_profile(
        user_id="local",
        display_name="Linus",
        embeddings=[vec],
        quality_scores=[0.96],
        dek=dek_a,
        key_id=key_id_a,
        device_id=dev_a.device_id,
        consent_given=True,
        model_version=SFACE_MODEL.version_tag,
    )

    assert sync_a.provision_recovery_key(passphrase) == key_id_a
    rep_a = sync_a.sync_now()
    assert rep_a.ok is True
    assert rep_a.uploaded_profiles == 1
    assert len(backend.embeddings) == 1

    # Verify uploaded cloud row passes ciphertext/nonce/AAD checks
    for emb in db_a.get_profile_embeddings(profile.id):
        verify_embedding_record_encrypted(emb, uid)

    # Device B setup (fresh empty machine under same account)
    ks_b = LocalKeyStore(tmp_path / "dev_b_ks", protector=DPAPIProtector())
    db_b = BiometricDatabase(tmp_path / "dev_b.db")
    gw_b = _FakeCloudGateway(backend, uid, "owner@example.com")
    sync_b = SyncEngine(db=db_b, keystore=ks_b, gateway=gw_b)

    # Restore key from cloud vault and sync profiles
    restored_key_id = sync_b.restore_recovery_key(passphrase)
    assert restored_key_id == key_id_a
    rep_b = sync_b.sync_now()
    assert rep_b.ok is True
    assert rep_b.downloaded_profiles == 1

    _, dek_b = ks_b.get_or_create_dek()
    gallery_b = db_b.load_active_recognition_gallery(dek=dek_b, user_id=uid)
    assert len(gallery_b) == 1
    assert gallery_b[0].display_name == "Linus"
    np.testing.assert_allclose(gallery_b[0].embeddings[0], vec, atol=1e-6)

    # Consent withdrawal on Device A -> syncs to Device B
    db_a.withdraw_consent(profile.id)
    assert sync_a.sync_now().ok is True
    assert sync_b.sync_now().ok is True
    assert db_b.load_active_recognition_gallery(dek=dek_b, user_id=uid) == []

    # Deletion on Device A -> purges cloud embeddings and syncs deletion to Device B
    db_a.delete_profile(profile.id)
    rep_del = sync_a.sync_now()
    assert rep_del.ok is True
    assert rep_del.deleted_profiles == 1
    assert len(backend.embeddings) == 0

    assert sync_b.sync_now().ok is True
    assert db_b.list_profiles(user_id=uid, include_deleted=False) == []

    # Revoking Device B blocks sync
    dev_b = ks_b.get_or_create_device_identity()
    gw_a.revoke_device(dev_b.device_id)
    rep_revoked = sync_b.sync_now()
    assert rep_revoked.ok is False
    assert "revoked" in rep_revoked.message.lower()

    db_a.close()
    db_b.close()


def test_upload_gate_blocks_unencrypted_or_mismatched_aad_and_flags_model_mismatch(
    tmp_path: Path,
) -> None:
    bad_record = EncryptedEmbeddingRecord(
        id="emb-bad",
        user_id="user-1",
        profile_id="prof-1",
        sample_index=0,
        model_version="sface_2021dec",
        embedding_dim=128,
        ciphertext_b64="AAAA",
        nonce_b64="AAAA",
        aad_b64="AAAA",
        key_id="dek-1",
        embedding_hash="hash",
        quality_score=1.0,
        deleted_at=None,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    with pytest.raises(ValueError, match="nonce"):
        verify_embedding_record_encrypted(bad_record, "user-1")

    backend = _InMemoryCloudBackend()
    uid = "user-model"
    now = datetime.now(timezone.utc).isoformat()
    backend.profiles["prof-legacy"] = {
        "id": "prof-legacy",
        "user_id": uid,
        "display_name": "Legacy Model",
        "notes": "",
        "model_version": "legacy_v0",
        "consent_status": "granted",
        "is_active": True,
        "version": 1,
        "deleted_at": None,
        "created_at": now,
        "updated_at": now,
    }

    ks = LocalKeyStore(tmp_path / "ks", protector=DPAPIProtector())
    _, dek = ks.get_or_create_dek()
    db = BiometricDatabase(tmp_path / "db.sqlite")
    gw = _FakeCloudGateway(backend, uid, "user@example.com")
    sync = SyncEngine(db=db, keystore=ks, gateway=gw)

    report = sync.sync_now()
    assert report.ok is True
    assert len(report.incompatible_profiles) == 1
    assert "legacy_v0" in report.incompatible_profiles[0]
    assert db.load_active_recognition_gallery(dek=dek, user_id=uid) == []
    db.close()


def test_stale_offline_upsert_cannot_restore_deleted_or_withdrawn_profile(
    tmp_path: Path,
) -> None:
    backend = _InMemoryCloudBackend()
    uid = "user-conflict"
    passphrase = "Conflict-Safe-Passphrase-2026!"

    ks1 = LocalKeyStore(tmp_path / "ks1", protector=DPAPIProtector())
    kid1, dek1 = ks1.get_or_create_dek()
    db1 = BiometricDatabase(tmp_path / "db1.sqlite")
    gw1 = _FakeCloudGateway(backend, uid, "conflict@example.com")
    sync1 = SyncEngine(db=db1, keystore=ks1, gateway=gw1)

    ks2 = LocalKeyStore(tmp_path / "ks2", protector=DPAPIProtector())
    db2 = BiometricDatabase(tmp_path / "db2.sqlite")
    gw2 = _FakeCloudGateway(backend, uid, "conflict@example.com")
    sync2 = SyncEngine(db=db2, keystore=ks2, gateway=gw2)

    vec = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    dev1 = ks1.get_or_create_device_identity()
    prof = db1.enroll_profile(
        user_id=uid,
        display_name="Conflict Subject",
        embeddings=[vec],
        quality_scores=[0.9],
        dek=dek1,
        key_id=kid1,
        device_id=dev1.device_id,
        consent_given=True,
    )
    sync1.provision_recovery_key(passphrase)
    assert sync1.sync_now().ok is True

    sync2.restore_recovery_key(passphrase)
    assert sync2.sync_now().ok is True

    # Device 2 goes offline and creates a stale local pending upsert queue item
    db2._enqueue(uid, "profile", prof.id, "upsert", {"profile_id": prof.id})

    # Meanwhile Device 1 deletes the profile and syncs
    db1.delete_profile(prof.id)
    assert sync1.sync_now().ok is True
    assert backend.profiles[prof.id]["deleted_at"] is not None

    # Device 2 reconnects: stale upsert MUST NOT resurrect deleted profile
    rep2 = sync2.sync_now()
    assert rep2.ok is True
    assert backend.profiles[prof.id]["deleted_at"] is not None
    assert backend.embeddings == {}
    assert db2.list_profiles(user_id=uid, include_deleted=False) == []
    db1.close()
    db2.close()


def test_cross_device_encrypted_photo_sync_and_deletion(tmp_path: Path) -> None:
    backend = _InMemoryCloudBackend()
    uid = "user-photo-sync"
    passphrase = "Photo-Sync-Secret-2026!"

    ks1 = LocalKeyStore(tmp_path / "ks1", protector=DPAPIProtector())
    kid1, dek1 = ks1.get_or_create_dek()
    dev1 = ks1.get_or_create_device_identity()
    db1 = BiometricDatabase(tmp_path / "db1.sqlite", photo_cache_dir=tmp_path / "cache1")
    gw1 = _FakeCloudGateway(backend, uid, "photo@example.com")
    sync1 = SyncEngine(db=db1, keystore=ks1, gateway=gw1)

    ks2 = LocalKeyStore(tmp_path / "ks2", protector=DPAPIProtector())
    db2 = BiometricDatabase(tmp_path / "db2.sqlite", photo_cache_dir=tmp_path / "cache2")
    gw2 = _FakeCloudGateway(backend, uid, "photo@example.com")
    sync2 = SyncEngine(db=db2, keystore=ks2, gateway=gw2)

    raw_jpeg = b"\xff\xd8\xff\xe0synthetic-profile-photo-data"
    vec = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    prof = db1.enroll_profile(
        user_id="local",
        display_name="Photo Sync User",
        embeddings=[vec],
        quality_scores=[0.95],
        dek=dek1,
        key_id=kid1,
        device_id=dev1.device_id,
        consent_given=True,
        photo_bytes=raw_jpeg,
        photo_consent_given=True,
    )

    # Verify upload guard refuses unencrypted JPEG bytes
    with pytest.raises(ValueError, match="unencrypted"):
        verify_photo_blob_encrypted(prof, raw_jpeg, "local")

    sync1.provision_recovery_key(passphrase)
    assert sync1.sync_now().ok is True
    assert len(backend.storage_objects) == 1
    uploaded_blob = next(iter(backend.storage_objects.values()))
    assert not uploaded_blob.startswith(b"\xff\xd8\xff")

    # Device 2 restores key, syncs photo cache, and decrypts photo locally
    sync2.restore_recovery_key(passphrase)
    assert sync2.sync_now().ok is True
    _, dek2 = ks2.get_or_create_dek()
    assert db2.load_decrypted_profile_photo(prof.id, dek=dek2) == raw_jpeg

    # Delete photo on Device 1 -> removes from cloud Storage and Device 2 local cache
    db1.delete_profile_photo(prof.id)
    assert sync1.sync_now().ok is True
    assert backend.storage_objects == {}
    assert sync2.sync_now().ok is True
    assert db2.load_decrypted_profile_photo(prof.id, dek=dek2) is None
    assert len(db2.load_active_recognition_gallery(dek=dek2, user_id=uid)) == 1

    db1.close()
    db2.close()
