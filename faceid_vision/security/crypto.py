"""AES-256-GCM authenticated encryption and cross-device key wrapping."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import uuid
from dataclasses import dataclass

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


KEY_CHECK_DOMAIN = b"faceid-vision-key-check-v1"
DEFAULT_KDF_ITERATIONS = 600_000
MIN_PASSPHRASE_LENGTH = 12
_WEAK_PASSPHRASES = {
    "password1234",
    "password12345",
    "123456789012",
    "qwertyuiop12",
    "faceidvision",
    "admin1234567",
}


def validate_recovery_passphrase(passphrase: str) -> tuple[bool, str]:
    """Enforce strong recovery passphrase complexity (12+ chars, >= 3 character classes)."""
    if not passphrase or len(passphrase) < MIN_PASSPHRASE_LENGTH:
        return (
            False,
            f"Recovery passphrase must be at least {MIN_PASSPHRASE_LENGTH} characters long.",
        )
    if len(set(passphrase)) < 5 or passphrase.strip().lower() in _WEAK_PASSPHRASES:
        return False, "Recovery passphrase is too predictable. Choose a more unique phrase."

    classes = sum(
        [
            any(c.isupper() for c in passphrase),
            any(c.islower() for c in passphrase),
            any(c.isdigit() for c in passphrase),
            any(not c.isalnum() for c in passphrase),
        ]
    )
    if classes < 3:
        return (
            False,
            "Use at least 3 of: uppercase letters, lowercase letters, numbers, and symbols.",
        )
    return True, "Strong recovery passphrase."


@dataclass(frozen=True, slots=True)
class EncryptedEmbeddingPayload:
    """Encrypted facial embedding bundle suitable for SQLite and Supabase storage."""

    ciphertext_b64: str
    nonce_b64: str
    aad_b64: str
    embedding_hash: str
    embedding_dim: int


@dataclass(frozen=True, slots=True)
class EncryptedPhotoPayload:
    """AES-256-GCM encrypted profile photo payload for local cache and Supabase Storage."""

    ciphertext_bytes: bytes
    nonce_b64: str
    aad_b64: str
    sha256_hex: str
    size_bytes: int
    mime_type: str


@dataclass(frozen=True, slots=True)
class WrappedKeyEnvelope:
    """Zero-knowledge wrapped Data Encryption Key (DEK) for cross-device recovery."""

    key_id: str
    kdf_algorithm: str
    kdf_iterations: int
    kdf_salt_b64: str
    wrapped_dek_b64: str
    wrap_nonce_b64: str
    key_check_b64: str


def generate_dek() -> bytes:
    """Generate a cryptographically random 256-bit Data Encryption Key."""
    return os.urandom(32)


def generate_key_id() -> str:
    """Generate a unique key identifier."""
    return f"dek-{uuid.uuid4().hex[:12]}"


def compute_key_check(dek: bytes) -> str:
    """Compute a non-reversible verification tag for a DEK."""
    tag = hmac.new(dek, KEY_CHECK_DOMAIN, hashlib.sha256).digest()
    return base64.b64encode(tag).decode("ascii")


def build_embedding_aad(
    user_id: str,
    profile_id: str,
    embedding_id: str,
    model_version: str,
) -> bytes:
    """Build canonical Additional Authenticated Data binding ciphertext to its metadata."""
    payload = {
        "embedding_id": embedding_id,
        "model_version": model_version,
        "profile_id": profile_id,
        "user_id": user_id,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def encrypt_embedding(
    dek: bytes,
    embedding: np.ndarray,
    aad: bytes,
) -> EncryptedEmbeddingPayload:
    """Encrypt a float32 facial embedding vector using AES-256-GCM with a unique 96-bit nonce."""
    if len(dek) != 32:
        raise ValueError("AES-256-GCM requires a 32-byte DEK.")

    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        raise ValueError("Cannot encrypt an empty embedding vector.")

    raw_bytes = vec.tobytes(order="C")
    nonce = os.urandom(12)
    ciphertext = AESGCM(dek).encrypt(nonce, raw_bytes, aad)
    keyed_hash = hmac.new(dek, raw_bytes, hashlib.sha256).hexdigest()

    return EncryptedEmbeddingPayload(
        ciphertext_b64=base64.b64encode(ciphertext).decode("ascii"),
        nonce_b64=base64.b64encode(nonce).decode("ascii"),
        aad_b64=base64.b64encode(aad).decode("ascii"),
        embedding_hash=keyed_hash,
        embedding_dim=int(vec.size),
    )


def decrypt_embedding(
    dek: bytes,
    ciphertext_b64: str,
    nonce_b64: str,
    aad: bytes,
    expected_dim: int = 128,
) -> np.ndarray:
    """Decrypt and authenticate an AES-256-GCM encrypted embedding vector."""
    if len(dek) != 32:
        raise ValueError("AES-256-GCM requires a 32-byte DEK.")

    ciphertext = base64.b64decode(ciphertext_b64)
    nonce = base64.b64decode(nonce_b64)
    plaintext = AESGCM(dek).decrypt(nonce, ciphertext, aad)

    vec = np.frombuffer(plaintext, dtype=np.float32).copy()
    if expected_dim and vec.size != expected_dim:
        raise ValueError(
            f"Decrypted embedding dimension mismatch: expected {expected_dim}, got {vec.size}."
        )
    return vec


def derive_kek_from_passphrase(
    passphrase: str,
    salt: bytes,
    iterations: int = DEFAULT_KDF_ITERATIONS,
    enforce_strength: bool = False,
) -> bytes:
    """Derive a 256-bit Key Encryption Key from a user recovery passphrase."""
    if not passphrase:
        raise ValueError("Recovery passphrase cannot be empty.")
    if enforce_strength:
        ok, msg = validate_recovery_passphrase(passphrase)
        if not ok:
            raise ValueError(msg)
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def wrap_dek_with_passphrase(
    dek: bytes,
    key_id: str,
    passphrase: str,
    iterations: int = DEFAULT_KDF_ITERATIONS,
) -> WrappedKeyEnvelope:
    """Wrap the local DEK using a passphrase-derived KEK for cross-device cloud recovery."""
    if len(dek) != 32:
        raise ValueError("DEK must be 32 bytes.")

    salt = os.urandom(16)
    kek = derive_kek_from_passphrase(
        passphrase,
        salt,
        iterations=iterations,
        enforce_strength=True,
    )
    nonce = os.urandom(12)
    aad = key_id.encode("utf-8")
    wrapped = AESGCM(kek).encrypt(nonce, dek, aad)

    return WrappedKeyEnvelope(
        key_id=key_id,
        kdf_algorithm="PBKDF2-HMAC-SHA256",
        kdf_iterations=iterations,
        kdf_salt_b64=base64.b64encode(salt).decode("ascii"),
        wrapped_dek_b64=base64.b64encode(wrapped).decode("ascii"),
        wrap_nonce_b64=base64.b64encode(nonce).decode("ascii"),
        key_check_b64=compute_key_check(dek),
    )


def unwrap_dek_with_passphrase(envelope: WrappedKeyEnvelope, passphrase: str) -> bytes:
    """Unwrap a cloud-stored DEK envelope using the user's recovery passphrase."""
    salt = base64.b64decode(envelope.kdf_salt_b64)
    wrapped = base64.b64decode(envelope.wrapped_dek_b64)
    nonce = base64.b64decode(envelope.wrap_nonce_b64)

    kek = derive_kek_from_passphrase(
        passphrase,
        salt,
        iterations=envelope.kdf_iterations,
    )
    dek = AESGCM(kek).decrypt(nonce, wrapped, envelope.key_id.encode("utf-8"))
    if not hmac.compare_digest(compute_key_check(dek), envelope.key_check_b64):
        raise ValueError("Unwrapped DEK failed key integrity verification.")
    return dek


def build_photo_aad(
    user_id: str,
    profile_id: str,
    photo_id: str,
    mime_type: str = "image/jpeg",
) -> bytes:
    """Build canonical AAD binding an encrypted profile photo to its owner and profile."""
    payload = {
        "mime_type": mime_type,
        "photo_id": photo_id,
        "profile_id": profile_id,
        "user_id": user_id,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def encrypt_photo(
    dek: bytes,
    image_bytes: bytes,
    aad: bytes,
    mime_type: str = "image/jpeg",
) -> EncryptedPhotoPayload:
    """Encrypt raw photo bytes locally with AES-256-GCM and a unique 96-bit nonce."""
    if len(dek) != 32:
        raise ValueError("AES-256-GCM requires a 32-byte DEK.")
    if not image_bytes:
        raise ValueError("Cannot encrypt empty photo data.")

    nonce = os.urandom(12)
    ciphertext = AESGCM(dek).encrypt(nonce, image_bytes, aad)
    sha256_hex = hashlib.sha256(ciphertext).hexdigest()

    return EncryptedPhotoPayload(
        ciphertext_bytes=ciphertext,
        nonce_b64=base64.b64encode(nonce).decode("ascii"),
        aad_b64=base64.b64encode(aad).decode("ascii"),
        sha256_hex=sha256_hex,
        size_bytes=len(ciphertext),
        mime_type=mime_type,
    )


def decrypt_photo(
    dek: bytes,
    ciphertext_bytes: bytes,
    nonce_b64: str,
    aad: bytes,
) -> bytes:
    """Decrypt and authenticate an AES-256-GCM encrypted profile photo."""
    if len(dek) != 32:
        raise ValueError("AES-256-GCM requires a 32-byte DEK.")
    nonce = base64.b64decode(nonce_b64)
    return AESGCM(dek).decrypt(nonce, ciphertext_bytes, aad)
