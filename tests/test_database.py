"""Tests for local SQLite encrypted storage, consent, deletion, and offline policy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from faceid_vision.security.crypto import generate_dek
from faceid_vision.storage.database import BiometricDatabase


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def test_enrollment_requires_consent_and_encrypts_embeddings(tmp_path: Path) -> None:
    db = BiometricDatabase(tmp_path / "bio.db")
    dek = generate_dek()
    v1 = _unit_vec(1)
    v2 = _unit_vec(2)

    with pytest.raises(ValueError, match="Explicit consent"):
        db.enroll_profile(
            user_id="local",
            display_name="No Consent",
            embeddings=[v1],
            quality_scores=[0.9],
            dek=dek,
            key_id="dek-1",
            device_id="dev-1",
            consent_given=False,
        )

    profile = db.enroll_profile(
        user_id="local",
        display_name="Ada Lovelace",
        embeddings=[v1, v1, v2],  # duplicate v1 should be deduplicated
        quality_scores=[0.95, 0.95, 0.91],
        dek=dek,
        key_id="dek-1",
        device_id="dev-1",
        consent_given=True,
    )
    assert profile.sample_count == 2
    assert profile.consent_status == "granted"

    gallery = db.load_active_recognition_gallery(dek=dek)
    assert len(gallery) == 1
    assert gallery[0].display_name == "Ada Lovelace"
    assert len(gallery[0].embeddings) == 2
    np.testing.assert_allclose(gallery[0].embeddings[0], v1, atol=1e-6)

    # Ensure raw SQLite does not contain plaintext float bytes
    conn = sqlite3.connect(str(tmp_path / "bio.db"))
    rows = conn.execute("SELECT ciphertext_b64 FROM face_embeddings").fetchall()
    conn.close()
    assert len(rows) == 2
    assert v1.tobytes().hex() not in rows[0][0]
    db.close()


def test_withdraw_consent_and_delete_profile(tmp_path: Path) -> None:
    db = BiometricDatabase(tmp_path / "bio.db")
    dek = generate_dek()
    profile = db.enroll_profile(
        user_id="user-abc",
        display_name="Grace Hopper",
        embeddings=[_unit_vec(10)],
        quality_scores=[0.92],
        dek=dek,
        key_id="dek-1",
        device_id="dev-1",
        consent_given=True,
    )
    assert len(db.load_active_recognition_gallery(dek=dek, user_id="user-abc")) == 1

    db.withdraw_consent(profile.id)
    assert len(db.load_active_recognition_gallery(dek=dek, user_id="user-abc")) == 0

    db.delete_profile(profile.id)
    assert db.get_profile_embeddings(profile.id) == []
    queue = db.get_pending_sync_queue("user-abc")
    assert any(q.operation == "delete" and q.entity_id == profile.id for q in queue)
    db.close()


def test_offline_authorization_policy_and_claim_local_profiles(tmp_path: Path) -> None:
    db = BiometricDatabase(tmp_path / "bio.db")
    dek = generate_dek()

    # Before any sync, local-only mode is authorized
    ok, _ = db.is_offline_recognition_authorized(device_id="dev-1", offline_policy_hours=24)
    assert ok is True

    # Set last_sync_at to 48 hours ago with 24h policy -> expired
    old_sync = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    db.set_sync_state("last_sync_at", old_sync)
    ok, reason = db.is_offline_recognition_authorized(device_id="dev-1", offline_policy_hours=24)
    assert ok is False
    assert "expired" in reason.lower()

    # Recent sync -> authorized
    recent_sync = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    db.set_sync_state("last_sync_at", recent_sync)
    ok, _ = db.is_offline_recognition_authorized(device_id="dev-1", offline_policy_hours=24)
    assert ok is True

    # Claim local profile onto authenticated user_id
    p = db.enroll_profile(
        user_id="local",
        display_name="Offline User",
        embeddings=[_unit_vec(5)],
        quality_scores=[0.9],
        dek=dek,
        key_id="dek-1",
        device_id="dev-1",
        consent_given=True,
    )
    claimed = db.claim_local_profiles("auth-user-99", dek)
    assert claimed == 1
    gallery = db.load_active_recognition_gallery(dek=dek, user_id="auth-user-99")
    assert len(gallery) == 1
    assert gallery[0].profile_id == p.id

    # Attempting to load gallery with another device's DEK skips undecryptable embeddings gracefully
    other_dek = generate_dek()
    assert db.load_active_recognition_gallery(dek=other_dek, user_id="auth-user-99") == []
    assert db.count_key_mismatched_embeddings(key_id="dek-other", user_id="auth-user-99") == 1
    db.close()


def test_encrypted_profile_photo_consent_replace_and_delete(tmp_path: Path) -> None:
    db = BiometricDatabase(tmp_path / "bio_photo.db", photo_cache_dir=tmp_path / "photo_cache")
    dek = generate_dek()
    fake_jpeg = b"\xff\xd8\xff\xe0synthetic-photo-bytes-v1"

    # Separate photo consent required
    with pytest.raises(ValueError, match="photo consent"):
        db.enroll_profile(
            user_id="user-p",
            display_name="Photo Missing Consent",
            embeddings=[_unit_vec(20)],
            quality_scores=[0.9],
            dek=dek,
            key_id="dek-p",
            device_id="dev-1",
            consent_given=True,
            photo_bytes=fake_jpeg,
            photo_consent_given=False,
        )

    prof = db.enroll_profile(
        user_id="user-p",
        display_name="Photo User",
        embeddings=[_unit_vec(21)],
        quality_scores=[0.9],
        dek=dek,
        key_id="dek-p",
        device_id="dev-1",
        consent_given=True,
        photo_bytes=fake_jpeg,
        photo_consent_given=True,
    )
    assert prof.photo_id is not None
    assert prof.photo_consent_given is True
    cache_path = db.get_cached_photo_path(prof.photo_id)
    assert cache_path.exists()
    assert not cache_path.read_bytes().startswith(b"\xff\xd8\xff")
    assert db.load_decrypted_profile_photo(prof.id, dek=dek, key_id="dek-p") == fake_jpeg

    # Replace photo -> removes old cache file and writes new encrypted file
    fake_jpeg_v2 = b"\xff\xd8\xff\xe0synthetic-photo-bytes-v2"
    old_photo_id = prof.photo_id
    updated = db.set_profile_photo(
        profile_id=prof.id,
        photo_bytes=fake_jpeg_v2,
        photo_consent_given=True,
        dek=dek,
        key_id="dek-p",
    )
    assert updated.photo_id != old_photo_id
    assert not db.get_cached_photo_path(old_photo_id).exists()
    assert db.load_decrypted_profile_photo(prof.id, dek=dek, key_id="dek-p") == fake_jpeg_v2

    # Delete photo only -> removes cached file & queues cloud deletion, preserves embeddings
    db.delete_profile_photo(prof.id)
    assert updated.photo_id is not None
    assert not db.get_cached_photo_path(updated.photo_id).exists()
    assert db.load_decrypted_profile_photo(prof.id, dek=dek, key_id="dek-p") is None
    assert len(db.load_active_recognition_gallery(dek=dek, user_id="user-p")) == 1
    assert any(q.operation == "photo_delete" for q in db.get_pending_sync_queue("user-p"))
    db.close()
