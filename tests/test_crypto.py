"""Tests for AES-256-GCM biometric embedding encryption and cross-device key wrapping."""

from __future__ import annotations

import base64

from cryptography.exceptions import InvalidTag
import numpy as np
import pytest

from faceid_vision.security.crypto import (
    build_embedding_aad,
    build_photo_aad,
    decrypt_embedding,
    decrypt_photo,
    encrypt_embedding,
    encrypt_photo,
    generate_dek,
    generate_key_id,
    unwrap_dek_with_passphrase,
    validate_recovery_passphrase,
    wrap_dek_with_passphrase,
)


def test_embedding_aes_gcm_roundtrip_and_unique_nonces() -> None:
    dek = generate_dek()
    vec = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    aad = build_embedding_aad("user-1", "prof-1", "emb-1", "sface_2021dec")

    p1 = encrypt_embedding(dek, vec, aad)
    p2 = encrypt_embedding(dek, vec, aad)

    assert p1.nonce_b64 != p2.nonce_b64
    assert len(base64.b64decode(p1.nonce_b64)) == 12
    assert p1.ciphertext_b64 != p2.ciphertext_b64
    assert p1.embedding_hash == p2.embedding_hash

    restored = decrypt_embedding(dek, p1.ciphertext_b64, p1.nonce_b64, aad, expected_dim=128)
    np.testing.assert_allclose(restored, vec, atol=1e-7)


def test_embedding_aad_tamper_fails_authentication() -> None:
    dek = generate_dek()
    vec = np.ones(128, dtype=np.float32)
    aad_good = build_embedding_aad("user-1", "prof-1", "emb-1", "sface_2021dec")
    aad_other_user = build_embedding_aad("user-2", "prof-1", "emb-1", "sface_2021dec")

    payload = encrypt_embedding(dek, vec, aad_good)

    with pytest.raises(InvalidTag):
        decrypt_embedding(dek, payload.ciphertext_b64, payload.nonce_b64, aad_other_user, 128)

    # Tamper ciphertext byte
    raw_ct = bytearray(base64.b64decode(payload.ciphertext_b64))
    raw_ct[0] ^= 0xFF
    tampered_b64 = base64.b64encode(bytes(raw_ct)).decode("ascii")
    with pytest.raises(InvalidTag):
        decrypt_embedding(dek, tampered_b64, payload.nonce_b64, aad_good, 128)


def test_cross_device_key_wrap_and_unwrap() -> None:
    dek = generate_dek()
    key_id = generate_key_id()
    passphrase = "Strong-Recovery-Passphrase-2026!"

    envelope = wrap_dek_with_passphrase(dek, key_id, passphrase, iterations=10_000)
    assert envelope.key_id == key_id
    assert base64.b64decode(envelope.wrapped_dek_b64) != dek

    recovered = unwrap_dek_with_passphrase(envelope, passphrase)
    assert recovered == dek

    with pytest.raises(InvalidTag):
        unwrap_dek_with_passphrase(envelope, "Wrong-Passphrase-999")


def test_strong_recovery_passphrase_enforcement() -> None:
    dek = generate_dek()
    key_id = generate_key_id()

    for weak in ("short1!", "onlylowercaseletters", "password1234", "aaaaaaaaaaaa"):
        ok, _ = validate_recovery_passphrase(weak)
        assert ok is False
        with pytest.raises(ValueError):
            wrap_dek_with_passphrase(dek, key_id, weak, iterations=10_000)

    ok, _ = validate_recovery_passphrase("Valid-Strong-Phrase-2026!")
    assert ok is True


def test_photo_aes_gcm_roundtrip_and_aad_tamper() -> None:
    dek = generate_dek()
    fake_jpeg = b"\xff\xd8\xff\xe0" + b"synthetic-jpeg-body-1234567890"
    aad = build_photo_aad("user-1", "prof-1", "photo-1", "image/jpeg")

    p1 = encrypt_photo(dek, fake_jpeg, aad, "image/jpeg")
    p2 = encrypt_photo(dek, fake_jpeg, aad, "image/jpeg")

    assert p1.nonce_b64 != p2.nonce_b64
    assert not p1.ciphertext_bytes.startswith(b"\xff\xd8\xff")
    assert decrypt_photo(dek, p1.ciphertext_bytes, p1.nonce_b64, aad) == fake_jpeg

    bad_aad = build_photo_aad("user-2", "prof-1", "photo-1", "image/jpeg")
    with pytest.raises(InvalidTag):
        decrypt_photo(dek, p1.ciphertext_bytes, p1.nonce_b64, bad_aad)
