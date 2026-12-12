"""Cryptographic primitives and Windows DPAPI local keystore."""

from faceid_vision.security.crypto import (
    EncryptedEmbeddingPayload,
    EncryptedPhotoPayload,
    WrappedKeyEnvelope,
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
from faceid_vision.security.keystore import (
    AppleKeychainSecretBackend,
    DPAPIProtector,
    DPAPISecretBackend,
    DeviceIdentity,
    LocalKeyStore,
    SecretBackend,
)

__all__ = [
    "EncryptedEmbeddingPayload",
    "EncryptedPhotoPayload",
    "WrappedKeyEnvelope",
    "build_embedding_aad",
    "build_photo_aad",
    "decrypt_embedding",
    "decrypt_photo",
    "encrypt_embedding",
    "encrypt_photo",
    "generate_dek",
    "generate_key_id",
    "unwrap_dek_with_passphrase",
    "validate_recovery_passphrase",
    "wrap_dek_with_passphrase",
    "AppleKeychainSecretBackend",
    "DeviceIdentity",
    "DPAPIProtector",
    "DPAPISecretBackend",
    "LocalKeyStore",
    "SecretBackend",
]
