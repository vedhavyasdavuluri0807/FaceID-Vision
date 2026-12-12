"""Encrypted bidirectional synchronization engine with offline queue and model checks."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from faceid_vision import __version__
from faceid_vision.cloud.supabase_client import CloudGateway
from faceid_vision.config import COMPATIBLE_RECOGNITION_MODELS, SFACE_MODEL
from faceid_vision.security.crypto import (
    unwrap_dek_with_passphrase,
    wrap_dek_with_passphrase,
)
from faceid_vision.security.keystore import DeviceIdentity, LocalKeyStore
from faceid_vision.storage.database import (
    BiometricDatabase,
    EncryptedEmbeddingRecord,
    ProfileRecord,
    utc_now_iso,
)


@dataclass(frozen=True, slots=True)
class SyncReport:
    """Summary of a completed synchronization run."""

    ok: bool
    message: str
    uploaded_profiles: int = 0
    downloaded_profiles: int = 0
    deleted_profiles: int = 0
    incompatible_profiles: list[str] = field(default_factory=list)
    synced_at: str = field(default_factory=utc_now_iso)


def verify_embedding_record_encrypted(
    emb: EncryptedEmbeddingRecord,
    expected_user_id: str,
) -> None:
    """Refuse upload unless the embedding payload passes ciphertext, nonce, and AAD checks."""
    if not emb.ciphertext_b64 or not emb.nonce_b64 or not emb.aad_b64 or not emb.key_id:
        raise ValueError(f"Embedding {emb.id} is missing required encryption fields.")

    nonce = base64.b64decode(emb.nonce_b64)
    if len(nonce) != 12:
        raise ValueError(f"Embedding {emb.id} has invalid AES-GCM nonce length ({len(nonce)}).")

    ciphertext = base64.b64decode(emb.ciphertext_b64)
    # 128 * 4 bytes float32 + 16-byte GCM tag = 528 bytes minimum for 128-D embeddings
    if len(ciphertext) < (emb.embedding_dim * 4 + 16):
        raise ValueError(f"Embedding {emb.id} ciphertext size is smaller than plaintext+tag.")

    aad_raw = base64.b64decode(emb.aad_b64)
    aad = json.loads(aad_raw.decode("utf-8"))
    if aad.get("user_id") != expected_user_id:
        raise PermissionError(
            f"Embedding {emb.id} AAD user_id ({aad.get('user_id')}) != authenticated user."
        )
    if aad.get("profile_id") != emb.profile_id or aad.get("embedding_id") != emb.id:
        raise ValueError(f"Embedding {emb.id} AAD metadata binding mismatch.")


def verify_photo_blob_encrypted(
    profile: ProfileRecord,
    ciphertext_bytes: bytes,
    expected_user_id: str,
) -> None:
    """Refuse photo upload unless explicit consent is granted and payload is AES-256-GCM ciphertext."""
    if not profile.photo_consent_given or profile.photo_deleted_at is not None:
        raise PermissionError(f"Profile {profile.id} does not have active photo consent.")
    if not profile.photo_id or not profile.photo_nonce_b64 or not profile.photo_aad_b64:
        raise ValueError(f"Profile {profile.id} photo metadata is incomplete.")
    # Reject raw unencrypted image headers defensively
    if ciphertext_bytes.startswith((b"\xff\xd8\xff", b"\x89PNG", b"RIFF", b"BM", b"GIF8")):
        raise ValueError("Refused upload: unencrypted image header detected.")
    nonce = base64.b64decode(profile.photo_nonce_b64)
    if len(nonce) != 12:
        raise ValueError(f"Profile {profile.id} photo has invalid nonce length ({len(nonce)}).")
    if len(ciphertext_bytes) < 32:
        raise ValueError(f"Profile {profile.id} photo ciphertext is unexpectedly short.")
    aad = json.loads(base64.b64decode(profile.photo_aad_b64).decode("utf-8"))
    if (
        aad.get("user_id") != expected_user_id
        or aad.get("profile_id") != profile.id
        or aad.get("photo_id") != profile.photo_id
    ):
        raise PermissionError(f"Profile {profile.id} photo AAD binding mismatch.")
    if profile.photo_sha256:
        actual_sha = hashlib.sha256(ciphertext_bytes).hexdigest()
        if actual_sha != profile.photo_sha256:
            raise ValueError(f"Profile {profile.id} encrypted photo checksum mismatch.")


class SyncEngine:
    """Coordinates encrypted push/pull synchronization and cross-device key provisioning."""

    def __init__(
        self,
        *,
        db: BiometricDatabase,
        keystore: LocalKeyStore,
        gateway: CloudGateway,
    ) -> None:
        self.db = db
        self.keystore = keystore
        self.gateway = gateway

    def _ensure_device_authorized(self) -> tuple[DeviceIdentity, str]:
        device = self.keystore.get_or_create_device_identity()
        registered = self.gateway.upsert_device(device, app_version=__version__)
        effective_device_id = str(registered.get("id", device.device_id))
        if not registered.get("is_authorized", True) or registered.get("revoked_at"):
            uid = self.gateway.current_user_id()
            if uid:
                self.db.upsert_device_cache(self.gateway.list_devices(), uid)
            raise PermissionError(
                "This device has been revoked in Authorized Devices. Access blocked."
            )
        return device, effective_device_id

    def provision_recovery_key(self, passphrase: str) -> str:
        """Wrap and upload local DEK to Supabase user_key_vault for cross-device recovery."""
        if not self.gateway.is_authenticated():
            raise PermissionError("Sign in before provisioning cross-device recovery key.")
        self._ensure_device_authorized()
        key_id, dek = self.keystore.get_or_create_dek()
        envelope = wrap_dek_with_passphrase(dek, key_id, passphrase)
        self.gateway.upsert_key_vault(envelope)
        return key_id

    def restore_recovery_key(self, passphrase: str) -> str:
        """Download and unwrap DEK from Supabase user_key_vault onto this device."""
        if not self.gateway.is_authenticated():
            raise PermissionError("Sign in before restoring your encryption key.")
        self._ensure_device_authorized()
        envelope = self.gateway.fetch_key_vault()
        if envelope is None:
            raise LookupError("No cloud key vault found for this account.")
        dek = unwrap_dek_with_passphrase(envelope, passphrase)
        self.keystore.save_dek(envelope.key_id, dek)
        return envelope.key_id

    def sync_now(self) -> SyncReport:
        """Execute full bidirectional encrypted sync with Supabase."""
        if not self.gateway.is_authenticated():
            return SyncReport(ok=False, message="Offline or not signed in.")

        uid = self.gateway.current_user_id()
        if not uid:
            return SyncReport(ok=False, message="Missing authenticated user ID.")

        key_id, dek = self.keystore.get_or_create_dek()

        # 1. Verify / register current device authorization before handling biometric data
        try:
            _device, effective_device_id = self._ensure_device_authorized()
        except PermissionError as exc:
            return SyncReport(ok=False, message=str(exc))

        # 2. Claim any offline-created 'local' profiles under this authenticated user_id
        self.db.claim_local_profiles(uid, dek)

        # 3. Pre-fetch remote profile state so stale offline edits never resurrect deleted/withdrawn profiles
        remote_profiles_pre = self.gateway.fetch_profiles()
        remote_by_id = {rp["id"]: rp for rp in remote_profiles_pre}

        uploaded = 0
        deleted = 0
        downloaded = 0
        incompatible: list[str] = []

        # 4. Process offline queue (uploads, photo deletes, consent withdrawals, deletions)
        queue_items = self.db.get_pending_sync_queue(uid)
        for item in queue_items:
            try:
                if item.entity_type == "photo" and item.operation == "photo_delete":
                    payload = json.loads(item.payload_json)
                    storage_path = payload.get("storage_path")
                    if storage_path:
                        self.gateway.delete_encrypted_photo(storage_path)
                    self.db.remove_sync_queue_item(item.id)
                    continue

                if item.entity_type == "profile":
                    pid = item.entity_id
                    remote_row = remote_by_id.get(pid)
                    if item.operation == "delete":
                        payload = json.loads(item.payload_json)
                        if remote_row and remote_row.get("photo_storage_path"):
                            self.gateway.delete_encrypted_photo(remote_row["photo_storage_path"])
                        self.gateway.soft_delete_profile(
                            pid,
                            payload.get("deleted_at") or utc_now_iso(),
                        )
                        self.db.mark_profile_synced(pid)
                        deleted += 1
                    else:
                        # Tombstone guard: remote deletion always wins over stale local upsert/withdraw
                        if remote_row and remote_row.get("deleted_at"):
                            self.db.remove_sync_queue_item(item.id)
                            continue
                        # Consent withdrawal guard: stale offline upsert cannot restore withdrawn consent
                        if (
                            remote_row
                            and remote_row.get("consent_status") == "withdrawn"
                            and item.operation == "upsert"
                        ):
                            self.db.remove_sync_queue_item(item.id)
                            continue

                        profile = self.db.get_profile(pid)
                        if profile is None:
                            self.db.remove_sync_queue_item(item.id)
                            continue
                        if profile.deleted_at:
                            if profile.photo_storage_path:
                                self.gateway.delete_encrypted_photo(profile.photo_storage_path)
                            self.gateway.soft_delete_profile(pid, profile.deleted_at)
                            self.db.mark_profile_synced(pid)
                            deleted += 1
                        else:
                            if profile.consent_status == "withdrawn" and profile.photo_storage_path:
                                self.gateway.delete_encrypted_photo(profile.photo_storage_path)
                            self.gateway.upsert_profile(
                                {
                                    "id": profile.id,
                                    "user_id": uid,
                                    "display_name": profile.display_name,
                                    "notes": profile.notes,
                                    "model_version": profile.model_version,
                                    "consent_status": profile.consent_status,
                                    "is_active": profile.is_active,
                                    "version": profile.version,
                                    "deleted_at": profile.deleted_at,
                                    "created_at": profile.created_at,
                                    "updated_at": profile.updated_at,
                                    "photo_id": profile.photo_id,
                                    "photo_storage_path": profile.photo_storage_path,
                                    "photo_nonce_b64": profile.photo_nonce_b64,
                                    "photo_aad_b64": profile.photo_aad_b64,
                                    "photo_key_id": profile.photo_key_id,
                                    "photo_mime_type": profile.photo_mime_type,
                                    "photo_size_bytes": profile.photo_size_bytes,
                                    "photo_sha256": profile.photo_sha256,
                                    "photo_consent_given": profile.photo_consent_given,
                                    "photo_consent_at": profile.photo_consent_at,
                                    "photo_deleted_at": profile.photo_deleted_at,
                                    "photo_updated_at": profile.photo_updated_at,
                                }
                            )
                            if profile.consent_status == "granted" and profile.is_active:
                                embeddings = self.db.get_profile_embeddings(pid)
                                emb_rows: list[dict[str, Any]] = []
                                for emb in embeddings:
                                    verify_embedding_record_encrypted(emb, uid)
                                    emb_rows.append(
                                        {
                                            "id": emb.id,
                                            "user_id": uid,
                                            "profile_id": emb.profile_id,
                                            "sample_index": emb.sample_index,
                                            "model_version": emb.model_version,
                                            "embedding_dim": emb.embedding_dim,
                                            "ciphertext_b64": emb.ciphertext_b64,
                                            "nonce_b64": emb.nonce_b64,
                                            "aad_b64": emb.aad_b64,
                                            "key_id": emb.key_id or key_id,
                                            "embedding_hash": emb.embedding_hash,
                                            "quality_score": emb.quality_score,
                                            "deleted_at": emb.deleted_at,
                                            "created_at": emb.created_at,
                                            "updated_at": emb.updated_at,
                                        }
                                    )
                                self.gateway.upsert_embeddings(emb_rows)

                                if (
                                    profile.photo_consent_given
                                    and profile.photo_deleted_at is None
                                    and profile.photo_id
                                    and profile.photo_storage_path
                                ):
                                    photo_file = self.db.get_cached_photo_path(profile.photo_id)
                                    if photo_file.exists():
                                        cipher_bytes = photo_file.read_bytes()
                                        verify_photo_blob_encrypted(profile, cipher_bytes, uid)
                                        self.gateway.upload_encrypted_photo(
                                            profile.photo_storage_path, cipher_bytes
                                        )

                            consents = self.db.get_consent_records(pid)
                            consent_rows = [
                                {
                                    "id": c.id,
                                    "user_id": uid,
                                    "profile_id": c.profile_id,
                                    "consent_given": c.consent_given,
                                    "consent_version": c.consent_version,
                                    "consent_text_hash": c.consent_text_hash,
                                    "device_id": c.device_id,
                                    "granted_at": c.granted_at,
                                    "withdrawn_at": c.withdrawn_at,
                                    "created_at": c.created_at,
                                    "updated_at": c.updated_at,
                                    "photo_consent_given": c.photo_consent_given,
                                }
                                for c in consents
                            ]
                            self.gateway.upsert_consents(consent_rows)
                            self.db.mark_profile_synced(pid)
                            uploaded += 1
                self.db.remove_sync_queue_item(item.id)
            except Exception as exc:
                self.db.record_sync_queue_error(item.id, str(exc))
                self.gateway.upsert_sync_metadata(
                    device_id=effective_device_id,
                    model_version=SFACE_MODEL.version_tag,
                    sync_status="error",
                    last_error=str(exc),
                )
                return SyncReport(
                    ok=False,
                    message=f"Sync failed while uploading {item.entity_id}: {exc}",
                    uploaded_profiles=uploaded,
                    deleted_profiles=deleted,
                )

        # 4. Pull remote profiles, encrypted embeddings, consent records, and devices
        remote_profiles = self.gateway.fetch_profiles()
        remote_embeddings = self.gateway.fetch_embeddings()
        remote_consents = self.gateway.fetch_consents()
        remote_devices = self.gateway.list_devices()

        emb_by_profile: dict[str, list[dict[str, Any]]] = {}
        for row in remote_embeddings:
            emb_by_profile.setdefault(row["profile_id"], []).append(row)

        consent_by_profile: dict[str, list[dict[str, Any]]] = {}
        for row in remote_consents:
            consent_by_profile.setdefault(row["profile_id"], []).append(row)

        for rp in remote_profiles:
            pid = rp["id"]
            model_ver = rp.get("model_version", "")
            if model_ver not in COMPATIBLE_RECOGNITION_MODELS:
                incompatible.append(f"{rp.get('display_name', pid)} ({model_ver})")

            self.db.upsert_remote_profile_bundle(
                profile=rp,
                embeddings=emb_by_profile.get(pid, []),
                consents=consent_by_profile.get(pid, []),
            )
            # Download and locally cache encrypted profile photo if active & consented
            r_photo_id = rp.get("photo_id")
            r_photo_path = rp.get("photo_storage_path")
            if (
                r_photo_id
                and r_photo_path
                and rp.get("deleted_at") is None
                and rp.get("consent_status") == "granted"
                and rp.get("is_active", True)
                and rp.get("photo_consent_given", False)
                and rp.get("photo_deleted_at") is None
            ):
                local_photo = self.db.get_cached_photo_path(r_photo_id)
                expected_sha = rp.get("photo_sha256")
                needs_download = not local_photo.exists()
                if not needs_download and expected_sha:
                    needs_download = hashlib.sha256(local_photo.read_bytes()).hexdigest() != expected_sha
                if needs_download:
                    try:
                        dl_bytes = self.gateway.download_encrypted_photo(r_photo_path)
                        if not expected_sha or hashlib.sha256(dl_bytes).hexdigest() == expected_sha:
                            self.db._write_cached_photo_file(r_photo_id, dl_bytes)
                    except Exception:
                        pass
            downloaded += 1

        self.db.upsert_device_cache(remote_devices, uid)
        now = utc_now_iso()
        self.db.set_sync_state("last_sync_at", now)
        self.gateway.upsert_sync_metadata(
            device_id=effective_device_id,
            model_version=SFACE_MODEL.version_tag,
            sync_status="synced",
            last_error=None,
        )

        note = "Synchronization complete."
        if incompatible:
            note += f" {len(incompatible)} profile(s) use a different model version."

        return SyncReport(
            ok=True,
            message=note,
            uploaded_profiles=uploaded,
            downloaded_profiles=downloaded,
            deleted_profiles=deleted,
            incompatible_profiles=incompatible,
            synced_at=now,
        )
