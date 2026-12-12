"""Thread-safe SQLite database for encrypted biometric embeddings and offline sync queue."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Any

from cryptography.exceptions import InvalidTag
import numpy as np

from faceid_vision.config import (
    COMPATIBLE_RECOGNITION_MODELS,
    CONSENT_POLICY_VERSION,
    CONSENT_STATEMENT,
    SFACE_MODEL,
)
from faceid_vision.security.crypto import (
    build_embedding_aad,
    build_photo_aad,
    decrypt_embedding,
    decrypt_photo,
    encrypt_embedding,
    encrypt_photo,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def parse_iso_dt(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp safely."""
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


@dataclass(frozen=True, slots=True)
class ProfileRecord:
    id: str
    user_id: str
    display_name: str
    notes: str
    model_version: str
    consent_status: str
    is_active: bool
    version: int
    sync_status: str
    deleted_at: str | None
    created_at: str
    updated_at: str
    sample_count: int = 0
    photo_id: str | None = None
    photo_storage_path: str | None = None
    photo_nonce_b64: str | None = None
    photo_aad_b64: str | None = None
    photo_key_id: str | None = None
    photo_mime_type: str | None = None
    photo_size_bytes: int | None = None
    photo_sha256: str | None = None
    photo_consent_given: bool = False
    photo_consent_at: str | None = None
    photo_deleted_at: str | None = None
    photo_updated_at: str | None = None


@dataclass(frozen=True, slots=True)
class EncryptedEmbeddingRecord:
    id: str
    user_id: str
    profile_id: str
    sample_index: int
    model_version: str
    embedding_dim: int
    ciphertext_b64: str
    nonce_b64: str
    aad_b64: str
    key_id: str
    embedding_hash: str
    quality_score: float
    deleted_at: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class ConsentRecord:
    id: str
    user_id: str
    profile_id: str
    consent_given: bool
    consent_version: str
    consent_text_hash: str
    device_id: str
    granted_at: str
    withdrawn_at: str | None
    created_at: str
    updated_at: str
    photo_consent_given: bool = False


@dataclass(frozen=True, slots=True)
class DeviceRecord:
    id: str
    user_id: str
    device_name: str
    device_fingerprint_hash: str
    platform: str
    app_version: str
    is_authorized: bool
    revoked_at: str | None
    last_seen_at: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class SyncQueueItem:
    id: int
    user_id: str
    entity_type: str
    entity_id: str
    operation: str
    payload_json: str
    attempts: int
    last_error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class DecryptedProfileEmbeddings:
    profile_id: str
    display_name: str
    model_version: str
    embeddings: list[np.ndarray]


class BiometricDatabase:
    """Local encrypted biometric store and offline synchronization queue."""

    def __init__(self, db_path: Path, photo_cache_dir: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.photo_cache_dir = Path(photo_cache_dir) if photo_cache_dir else (self.db_path.parent / "photo_cache")
        self.photo_cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    model_version TEXT NOT NULL,
                    consent_status TEXT NOT NULL DEFAULT 'granted',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    version INTEGER NOT NULL DEFAULT 1,
                    sync_status TEXT NOT NULL DEFAULT 'pending',
                    deleted_at TEXT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_local_profiles_active
                    ON profiles(user_id, is_active, consent_status, deleted_at);

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    sample_index INTEGER NOT NULL DEFAULT 0,
                    model_version TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL DEFAULT 128,
                    ciphertext_b64 TEXT NOT NULL,
                    nonce_b64 TEXT NOT NULL,
                    aad_b64 TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    embedding_hash TEXT NOT NULL,
                    quality_score REAL NOT NULL DEFAULT 1.0,
                    deleted_at TEXT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(profile_id, embedding_hash)
                );

                CREATE INDEX IF NOT EXISTS idx_local_embeddings_profile
                    ON face_embeddings(profile_id, deleted_at);

                CREATE TABLE IF NOT EXISTS consent_records (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                    consent_given INTEGER NOT NULL,
                    consent_version TEXT NOT NULL,
                    consent_text_hash TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    granted_at TEXT NOT NULL,
                    withdrawn_at TEXT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS registered_devices (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    device_name TEXT NOT NULL,
                    device_fingerprint_hash TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    app_version TEXT NOT NULL,
                    is_authorized INTEGER NOT NULL DEFAULT 1,
                    revoked_at TEXT NULL,
                    last_seen_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sync_queue_entity
                    ON sync_queue(entity_type, entity_id);

                CREATE TABLE IF NOT EXISTS sync_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._ensure_photo_columns()

    def _ensure_photo_columns(self) -> None:
        existing_prof = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(profiles)").fetchall()
        }
        profile_cols = {
            "photo_id": "TEXT NULL",
            "photo_storage_path": "TEXT NULL",
            "photo_nonce_b64": "TEXT NULL",
            "photo_aad_b64": "TEXT NULL",
            "photo_key_id": "TEXT NULL",
            "photo_mime_type": "TEXT NULL",
            "photo_size_bytes": "INTEGER NULL",
            "photo_sha256": "TEXT NULL",
            "photo_consent_given": "INTEGER NOT NULL DEFAULT 0",
            "photo_consent_at": "TEXT NULL",
            "photo_deleted_at": "TEXT NULL",
            "photo_updated_at": "TEXT NULL",
        }
        for col, col_def in profile_cols.items():
            if col not in existing_prof:
                self._conn.execute(f"ALTER TABLE profiles ADD COLUMN {col} {col_def}")

        existing_cons = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(consent_records)").fetchall()
        }
        if "photo_consent_given" not in existing_cons:
            self._conn.execute(
                "ALTER TABLE consent_records ADD COLUMN photo_consent_given INTEGER NOT NULL DEFAULT 0"
            )

    def get_cached_photo_path(self, photo_id: str) -> Path:
        return self.photo_cache_dir / f"{photo_id}.enc"

    def _remove_cached_photo_file(self, photo_id: str | None) -> None:
        if not photo_id:
            return
        self.get_cached_photo_path(photo_id).unlink(missing_ok=True)

    def _write_cached_photo_file(self, photo_id: str, ciphertext_bytes: bytes) -> Path:
        self.photo_cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.get_cached_photo_path(photo_id)
        tmp = target.with_suffix(".enc.tmp")
        tmp.write_bytes(ciphertext_bytes)
        tmp.replace(target)
        return target

    def _enqueue(
        self,
        user_id: str,
        entity_type: str,
        entity_id: str,
        operation: str,
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        # Coalesce pending queue entries for the same entity + operation
        self._conn.execute(
            """
            DELETE FROM sync_queue
            WHERE entity_type = ? AND entity_id = ? AND operation = ?
            """,
            (entity_type, entity_id, operation),
        )
        self._conn.execute(
            """
            INSERT INTO sync_queue (
                user_id, entity_type, entity_id, operation, payload_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                entity_type,
                entity_id,
                operation,
                json.dumps(payload, separators=(",", ":")),
                now,
                now,
            ),
        )

    def enroll_profile(
        self,
        *,
        user_id: str,
        display_name: str,
        embeddings: list[np.ndarray],
        quality_scores: list[float] | None,
        dek: bytes,
        key_id: str,
        device_id: str,
        consent_given: bool,
        notes: str = "",
        model_version: str = SFACE_MODEL.version_tag,
        profile_id: str | None = None,
        photo_bytes: bytes | None = None,
        photo_consent_given: bool = False,
        photo_mime_type: str = "image/jpeg",
    ) -> ProfileRecord:
        """Create a new profile with explicit consent, encrypted embeddings, and optional encrypted photo."""
        if not consent_given:
            raise ValueError("Explicit consent is required before enrolling facial embeddings.")
        if photo_bytes is not None and not photo_consent_given:
            raise ValueError("Separate explicit photo consent is required before saving a profile photo.")
        cleaned_name = display_name.strip()
        if not cleaned_name:
            raise ValueError("Profile display name cannot be empty.")
        if not embeddings:
            raise ValueError("At least one facial sample embedding is required.")

        pid = profile_id or str(uuid.uuid4())
        now = utc_now_iso()
        consent_id = str(uuid.uuid4())
        consent_hash = hashlib.sha256(CONSENT_STATEMENT.encode("utf-8")).hexdigest()
        scores = quality_scores or [1.0] * len(embeddings)

        photo_id: str | None = None
        photo_storage_path: str | None = None
        photo_nonce_b64: str | None = None
        photo_aad_b64: str | None = None
        photo_key_id: str | None = None
        photo_mime: str | None = None
        photo_size: int | None = None
        photo_sha256: str | None = None
        photo_consent_at: str | None = None
        photo_updated_at: str | None = None
        encrypted_photo_bytes: bytes | None = None

        if photo_bytes is not None:
            photo_id = str(uuid.uuid4())
            photo_aad = build_photo_aad(user_id, pid, photo_id, photo_mime_type)
            enc_photo = encrypt_photo(dek, photo_bytes, photo_aad, mime_type=photo_mime_type)
            photo_storage_path = f"{user_id}/{pid}/{photo_id}.enc"
            photo_nonce_b64 = enc_photo.nonce_b64
            photo_aad_b64 = enc_photo.aad_b64
            photo_key_id = key_id
            photo_mime = enc_photo.mime_type
            photo_size = enc_photo.size_bytes
            photo_sha256 = enc_photo.sha256_hex
            photo_consent_at = now
            photo_updated_at = now
            encrypted_photo_bytes = enc_photo.ciphertext_bytes

        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    INSERT INTO profiles (
                        id, user_id, display_name, notes, model_version,
                        consent_status, is_active, version, sync_status,
                        deleted_at, created_at, updated_at,
                        photo_id, photo_storage_path, photo_nonce_b64, photo_aad_b64,
                        photo_key_id, photo_mime_type, photo_size_bytes, photo_sha256,
                        photo_consent_given, photo_consent_at, photo_deleted_at, photo_updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'granted', 1, 1, 'pending', NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        pid,
                        user_id,
                        cleaned_name,
                        notes.strip(),
                        model_version,
                        now,
                        now,
                        photo_id,
                        photo_storage_path,
                        photo_nonce_b64,
                        photo_aad_b64,
                        photo_key_id,
                        photo_mime,
                        photo_size,
                        photo_sha256,
                        1 if photo_consent_given else 0,
                        photo_consent_at,
                        photo_updated_at,
                    ),
                )

                self._conn.execute(
                    """
                    INSERT INTO consent_records (
                        id, user_id, profile_id, consent_given, consent_version,
                        consent_text_hash, device_id, granted_at, withdrawn_at,
                        created_at, updated_at, photo_consent_given
                    ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (
                        consent_id,
                        user_id,
                        pid,
                        CONSENT_POLICY_VERSION,
                        consent_hash,
                        device_id,
                        now,
                        now,
                        now,
                        1 if photo_consent_given else 0,
                    ),
                )

                seen_hashes: set[str] = set()
                inserted_samples = 0
                for idx, emb in enumerate(embeddings):
                    emb_id = str(uuid.uuid4())
                    aad = build_embedding_aad(user_id, pid, emb_id, model_version)
                    payload = encrypt_embedding(dek, emb, aad)
                    if payload.embedding_hash in seen_hashes:
                        continue
                    seen_hashes.add(payload.embedding_hash)
                    q = float(scores[idx]) if idx < len(scores) else 1.0
                    self._conn.execute(
                        """
                        INSERT INTO face_embeddings (
                            id, user_id, profile_id, sample_index, model_version,
                            embedding_dim, ciphertext_b64, nonce_b64, aad_b64,
                            key_id, embedding_hash, quality_score,
                            deleted_at, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                        """,
                        (
                            emb_id,
                            user_id,
                            pid,
                            inserted_samples,
                            model_version,
                            payload.embedding_dim,
                            payload.ciphertext_b64,
                            payload.nonce_b64,
                            payload.aad_b64,
                            key_id,
                            payload.embedding_hash,
                            q,
                            now,
                            now,
                        ),
                    )
                    inserted_samples += 1

                self._enqueue(
                    user_id=user_id,
                    entity_type="profile",
                    entity_id=pid,
                    operation="upsert",
                    payload={"profile_id": pid},
                )
                if encrypted_photo_bytes is not None and photo_id is not None:
                    self._write_cached_photo_file(photo_id, encrypted_photo_bytes)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        profile = self.get_profile(pid)
        assert profile is not None
        return profile

    def get_profile(self, profile_id: str) -> ProfileRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT p.*,
                       (SELECT COUNT(*) FROM face_embeddings e
                        WHERE e.profile_id = p.id AND e.deleted_at IS NULL) AS sample_count
                FROM profiles p
                WHERE p.id = ?
                """,
                (profile_id,),
            ).fetchone()
            return self._row_to_profile(row) if row else None

    def list_profiles(
        self,
        user_id: str | None = None,
        include_deleted: bool = False,
        include_withdrawn: bool = True,
    ) -> list[ProfileRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("(p.user_id = ? OR p.user_id = 'local')")
            params.append(user_id)
        if not include_deleted:
            clauses.append("p.deleted_at IS NULL")
        if not include_withdrawn:
            clauses.append("p.consent_status = 'granted' AND p.is_active = 1")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT p.*,
                       (SELECT COUNT(*) FROM face_embeddings e
                        WHERE e.profile_id = p.id AND e.deleted_at IS NULL) AS sample_count
                FROM profiles p
                {where}
                ORDER BY p.created_at DESC
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_profile(r) for r in rows]

    def withdraw_consent(self, profile_id: str) -> None:
        """Withdraw consent for a profile, immediately disabling recognition, purging local photo, and queueing sync."""
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, version, photo_id, photo_storage_path FROM profiles WHERE id = ?",
                (profile_id,),
            ).fetchone()
            if not row:
                return
            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    UPDATE profiles
                    SET consent_status = 'withdrawn',
                        is_active = 0,
                        photo_consent_given = 0,
                        photo_deleted_at = COALESCE(photo_deleted_at, CASE WHEN photo_id IS NOT NULL THEN ? ELSE NULL END),
                        photo_updated_at = CASE WHEN photo_id IS NOT NULL THEN ? ELSE photo_updated_at END,
                        version = version + 1,
                        sync_status = 'pending',
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now, now, now, profile_id),
                )
                self._conn.execute(
                    """
                    UPDATE consent_records
                    SET consent_given = 0,
                        photo_consent_given = 0,
                        withdrawn_at = ?,
                        updated_at = ?
                    WHERE profile_id = ? AND withdrawn_at IS NULL
                    """,
                    (now, now, profile_id),
                )
                if row["photo_storage_path"]:
                    self._enqueue(
                        user_id=row["user_id"],
                        entity_type="photo",
                        entity_id=profile_id,
                        operation="photo_delete",
                        payload={
                            "profile_id": profile_id,
                            "storage_path": row["photo_storage_path"],
                        },
                    )
                # Coalesce any prior pending upsert so sync performs a single clean update
                self._conn.execute(
                    "DELETE FROM sync_queue WHERE entity_type = 'profile' AND entity_id = ? AND operation = 'upsert'",
                    (profile_id,),
                )
                self._enqueue(
                    user_id=row["user_id"],
                    entity_type="profile",
                    entity_id=profile_id,
                    operation="withdraw_consent",
                    payload={"profile_id": profile_id, "withdrawn_at": now},
                )
                self._remove_cached_photo_file(row["photo_id"])
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def delete_profile(self, profile_id: str, hard_delete_local: bool = False) -> None:
        """Delete a profile, purge encrypted embeddings & cached photo locally, and queue cloud deletion."""
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, photo_id, photo_storage_path FROM profiles WHERE id = ?",
                (profile_id,),
            ).fetchone()
            if not row:
                return
            uid = row["user_id"]
            self._conn.execute("BEGIN")
            try:
                if hard_delete_local:
                    self._conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
                else:
                    self._conn.execute(
                        """
                        UPDATE profiles
                        SET is_active = 0,
                            consent_status = 'withdrawn',
                            photo_consent_given = 0,
                            photo_deleted_at = COALESCE(photo_deleted_at, CASE WHEN photo_id IS NOT NULL THEN ? ELSE NULL END),
                            deleted_at = ?,
                            version = version + 1,
                            sync_status = 'deleted',
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (now, now, now, profile_id),
                    )
                    self._conn.execute(
                        "DELETE FROM face_embeddings WHERE profile_id = ?",
                        (profile_id,),
                    )
                if row["photo_storage_path"]:
                    self._enqueue(
                        user_id=uid,
                        entity_type="photo",
                        entity_id=profile_id,
                        operation="photo_delete",
                        payload={
                            "profile_id": profile_id,
                            "storage_path": row["photo_storage_path"],
                        },
                    )
                # Deletion supersedes any earlier pending upsert or consent withdrawal
                self._conn.execute(
                    """
                    DELETE FROM sync_queue
                    WHERE entity_type = 'profile' AND entity_id = ? AND operation != 'delete'
                    """,
                    (profile_id,),
                )
                self._enqueue(
                    user_id=uid,
                    entity_type="profile",
                    entity_id=profile_id,
                    operation="delete",
                    payload={"profile_id": profile_id, "deleted_at": now},
                )
                self._remove_cached_photo_file(row["photo_id"])
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def set_profile_photo(
        self,
        *,
        profile_id: str,
        photo_bytes: bytes,
        photo_consent_given: bool,
        dek: bytes,
        key_id: str,
        mime_type: str = "image/jpeg",
    ) -> ProfileRecord:
        """Encrypt and save or replace a profile's optional photo with explicit photo consent."""
        if not photo_consent_given:
            raise ValueError("Explicit photo consent is required before saving a profile photo.")
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM profiles WHERE id = ?", (profile_id,)
            ).fetchone()
            if not row:
                raise LookupError(f"Profile {profile_id} not found.")
            if row["deleted_at"] is not None or row["consent_status"] != "granted":
                raise PermissionError("Cannot attach a photo to a deleted or consent-withdrawn profile.")

            uid = row["user_id"]
            old_photo_id = row["photo_id"]
            old_storage_path = row["photo_storage_path"]

            new_photo_id = str(uuid.uuid4())
            aad = build_photo_aad(uid, profile_id, new_photo_id, mime_type)
            enc = encrypt_photo(dek, photo_bytes, aad, mime_type=mime_type)
            storage_path = f"{uid}/{profile_id}/{new_photo_id}.enc"

            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    UPDATE profiles
                    SET photo_id = ?,
                        photo_storage_path = ?,
                        photo_nonce_b64 = ?,
                        photo_aad_b64 = ?,
                        photo_key_id = ?,
                        photo_mime_type = ?,
                        photo_size_bytes = ?,
                        photo_sha256 = ?,
                        photo_consent_given = 1,
                        photo_consent_at = ?,
                        photo_deleted_at = NULL,
                        photo_updated_at = ?,
                        version = version + 1,
                        sync_status = 'pending',
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_photo_id,
                        storage_path,
                        enc.nonce_b64,
                        enc.aad_b64,
                        key_id,
                        enc.mime_type,
                        enc.size_bytes,
                        enc.sha256_hex,
                        now,
                        now,
                        now,
                        profile_id,
                    ),
                )
                self._conn.execute(
                    "UPDATE consent_records SET photo_consent_given = 1, updated_at = ? WHERE profile_id = ? AND withdrawn_at IS NULL",
                    (now, profile_id),
                )
                if old_storage_path and old_storage_path != storage_path:
                    self._enqueue(
                        user_id=uid,
                        entity_type="photo",
                        entity_id=f"{profile_id}:{old_photo_id}",
                        operation="photo_delete",
                        payload={"profile_id": profile_id, "storage_path": old_storage_path},
                    )
                self._enqueue(
                    user_id=uid,
                    entity_type="profile",
                    entity_id=profile_id,
                    operation="upsert",
                    payload={"profile_id": profile_id},
                )
                self._write_cached_photo_file(new_photo_id, enc.ciphertext_bytes)
                self._remove_cached_photo_file(old_photo_id)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        updated = self.get_profile(profile_id)
        assert updated is not None
        return updated

    def delete_profile_photo(self, profile_id: str) -> None:
        """Delete a profile's photo locally and queue cloud Storage deletion without removing embeddings."""
        now = utc_now_iso()
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id, photo_id, photo_storage_path FROM profiles WHERE id = ?",
                (profile_id,),
            ).fetchone()
            if not row or not row["photo_id"]:
                return
            uid = row["user_id"]
            old_photo_id = row["photo_id"]
            old_storage_path = row["photo_storage_path"]

            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    UPDATE profiles
                    SET photo_nonce_b64 = NULL,
                        photo_aad_b64 = NULL,
                        photo_key_id = NULL,
                        photo_size_bytes = NULL,
                        photo_sha256 = NULL,
                        photo_consent_given = 0,
                        photo_deleted_at = ?,
                        photo_updated_at = ?,
                        version = version + 1,
                        sync_status = 'pending',
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (now, now, now, profile_id),
                )
                self._conn.execute(
                    "UPDATE consent_records SET photo_consent_given = 0, updated_at = ? WHERE profile_id = ? AND withdrawn_at IS NULL",
                    (now, profile_id),
                )
                if old_storage_path:
                    self._enqueue(
                        user_id=uid,
                        entity_type="photo",
                        entity_id=profile_id,
                        operation="photo_delete",
                        payload={"profile_id": profile_id, "storage_path": old_storage_path},
                    )
                self._enqueue(
                    user_id=uid,
                    entity_type="profile",
                    entity_id=profile_id,
                    operation="upsert",
                    payload={"profile_id": profile_id},
                )
                self._remove_cached_photo_file(old_photo_id)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def load_decrypted_profile_photo(
        self,
        profile_id: str,
        *,
        dek: bytes,
        key_id: str | None = None,
    ) -> bytes | None:
        """Decrypt a locally cached profile photo into memory if consented and valid."""
        profile = self.get_profile(profile_id)
        if profile is None:
            return None
        if (
            profile.deleted_at is not None
            or not profile.is_active
            or profile.consent_status != "granted"
            or not profile.photo_consent_given
            or profile.photo_deleted_at is not None
            or not profile.photo_id
            or not profile.photo_nonce_b64
        ):
            return None
        if key_id is not None and profile.photo_key_id and profile.photo_key_id != key_id:
            return None

        cache_path = self.get_cached_photo_path(profile.photo_id)
        if not cache_path.exists():
            return None
        ciphertext = cache_path.read_bytes()
        if profile.photo_sha256:
            if hashlib.sha256(ciphertext).hexdigest() != profile.photo_sha256:
                return None

        aad = build_photo_aad(
            profile.user_id,
            profile.id,
            profile.photo_id,
            profile.photo_mime_type or "image/jpeg",
        )
        try:
            return decrypt_photo(dek, ciphertext, profile.photo_nonce_b64, aad)
        except InvalidTag:
            return None

    def load_active_recognition_gallery(
        self,
        *,
        dek: bytes,
        user_id: str | None = None,
        key_id: str | None = None,
        compatible_models: tuple[str, ...] = COMPATIBLE_RECOGNITION_MODELS,
    ) -> list[DecryptedProfileEmbeddings]:
        """Decrypt active, consented, model-compatible embeddings into memory for live recognition."""
        with self._lock:
            clauses = [
                "p.deleted_at IS NULL",
                "p.is_active = 1",
                "p.consent_status = 'granted'",
                "e.deleted_at IS NULL",
            ]
            params: list[Any] = []
            if user_id:
                clauses.append("(p.user_id = ? OR p.user_id = 'local')")
                params.append(user_id)

            placeholders = ",".join("?" for _ in compatible_models)
            clauses.append(f"e.model_version IN ({placeholders})")
            params.extend(compatible_models)

            rows = self._conn.execute(
                f"""
                SELECT p.id AS profile_id,
                       p.display_name,
                       p.user_id AS profile_user_id,
                       p.model_version AS profile_model,
                       e.id AS embedding_id,
                       e.user_id AS emb_user_id,
                       e.model_version AS emb_model,
                       e.key_id AS emb_key_id,
                       e.embedding_dim,
                       e.ciphertext_b64,
                       e.nonce_b64
                FROM profiles p
                JOIN face_embeddings e ON e.profile_id = p.id
                WHERE {' AND '.join(clauses)}
                ORDER BY p.display_name ASC, e.sample_index ASC
                """,
                tuple(params),
            ).fetchall()

        grouped: dict[str, DecryptedProfileEmbeddings] = {}
        for row in rows:
            if key_id is not None and row["emb_key_id"] != key_id:
                continue
            aad = build_embedding_aad(
                row["emb_user_id"],
                row["profile_id"],
                row["embedding_id"],
                row["emb_model"],
            )
            try:
                vec = decrypt_embedding(
                    dek=dek,
                    ciphertext_b64=row["ciphertext_b64"],
                    nonce_b64=row["nonce_b64"],
                    aad=aad,
                    expected_dim=int(row["embedding_dim"]),
                )
            except InvalidTag:
                # Encrypted under another device's DEK before key recovery on this machine
                continue
            pid = row["profile_id"]
            if pid not in grouped:
                grouped[pid] = DecryptedProfileEmbeddings(
                    profile_id=pid,
                    display_name=row["display_name"],
                    model_version=row["profile_model"],
                    embeddings=[],
                )
            grouped[pid].embeddings.append(vec)
        return list(grouped.values())

    def count_key_mismatched_embeddings(
        self,
        *,
        key_id: str,
        user_id: str | None = None,
    ) -> int:
        """Count active embeddings encrypted under a different DEK key_id."""
        with self._lock:
            clauses = [
                "p.deleted_at IS NULL",
                "p.is_active = 1",
                "p.consent_status = 'granted'",
                "e.deleted_at IS NULL",
                "e.key_id != ?",
            ]
            params: list[Any] = [key_id]
            if user_id:
                clauses.append("(p.user_id = ? OR p.user_id = 'local')")
                params.append(user_id)
            row = self._conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM face_embeddings e
                JOIN profiles p ON p.id = e.profile_id
                WHERE {' AND '.join(clauses)}
                """,
                tuple(params),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def claim_local_profiles(self, user_id: str, dek: bytes) -> int:
        """Re-bind offline-created 'local' profiles to the authenticated user_id and re-encrypt AAD."""
        with self._lock:
            local_profiles = self._conn.execute(
                "SELECT * FROM profiles WHERE user_id = 'local'"
            ).fetchall()
            if not local_profiles:
                return 0

            now = utc_now_iso()
            self._conn.execute("BEGIN")
            try:
                for p_row in local_profiles:
                    pid = p_row["id"]
                    emb_rows = self._conn.execute(
                        "SELECT * FROM face_embeddings WHERE profile_id = ? AND user_id = 'local'",
                        (pid,),
                    ).fetchall()
                    for e_row in emb_rows:
                        old_aad = build_embedding_aad(
                            "local", pid, e_row["id"], e_row["model_version"]
                        )
                        vec = decrypt_embedding(
                            dek,
                            e_row["ciphertext_b64"],
                            e_row["nonce_b64"],
                            old_aad,
                            expected_dim=int(e_row["embedding_dim"]),
                        )
                        new_aad = build_embedding_aad(
                            user_id, pid, e_row["id"], e_row["model_version"]
                        )
                        reencrypted = encrypt_embedding(dek, vec, new_aad)
                        self._conn.execute(
                            """
                            UPDATE face_embeddings
                            SET user_id = ?,
                                ciphertext_b64 = ?,
                                nonce_b64 = ?,
                                aad_b64 = ?,
                                embedding_hash = ?,
                                updated_at = ?
                            WHERE id = ?
                            """,
                            (
                                user_id,
                                reencrypted.ciphertext_b64,
                                reencrypted.nonce_b64,
                                reencrypted.aad_b64,
                                reencrypted.embedding_hash,
                                now,
                                e_row["id"],
                            ),
                        )

                    # Re-encrypt locally cached photo AAD under authenticated user_id
                    if (
                        p_row["photo_id"]
                        and p_row["photo_deleted_at"] is None
                        and p_row["photo_consent_given"]
                        and p_row["photo_nonce_b64"]
                    ):
                        cache_path = self.get_cached_photo_path(p_row["photo_id"])
                        if cache_path.exists():
                            mime = p_row["photo_mime_type"] or "image/jpeg"
                            old_photo_aad = build_photo_aad("local", pid, p_row["photo_id"], mime)
                            plain_img = decrypt_photo(
                                dek,
                                cache_path.read_bytes(),
                                p_row["photo_nonce_b64"],
                                old_photo_aad,
                            )
                            new_photo_aad = build_photo_aad(user_id, pid, p_row["photo_id"], mime)
                            re_photo = encrypt_photo(dek, plain_img, new_photo_aad, mime_type=mime)
                            self._write_cached_photo_file(p_row["photo_id"], re_photo.ciphertext_bytes)
                            self._conn.execute(
                                """
                                UPDATE profiles
                                SET photo_storage_path = ?,
                                    photo_nonce_b64 = ?,
                                    photo_aad_b64 = ?,
                                    photo_size_bytes = ?,
                                    photo_sha256 = ?,
                                    photo_updated_at = ?
                                WHERE id = ?
                                """,
                                (
                                    f"{user_id}/{pid}/{p_row['photo_id']}.enc",
                                    re_photo.nonce_b64,
                                    re_photo.aad_b64,
                                    re_photo.size_bytes,
                                    re_photo.sha256_hex,
                                    now,
                                    pid,
                                ),
                            )

                    self._conn.execute(
                        "UPDATE profiles SET user_id = ?, sync_status = 'pending', updated_at = ? WHERE id = ?",
                        (user_id, now, pid),
                    )
                    self._conn.execute(
                        "UPDATE consent_records SET user_id = ?, updated_at = ? WHERE profile_id = ?",
                        (user_id, now, pid),
                    )
                    self._conn.execute(
                        "UPDATE sync_queue SET user_id = ?, updated_at = ? WHERE entity_id = ?",
                        (user_id, now, pid),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return len(local_profiles)

    def get_profile_embeddings(self, profile_id: str) -> list[EncryptedEmbeddingRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM face_embeddings
                WHERE profile_id = ? AND deleted_at IS NULL
                ORDER BY sample_index ASC
                """,
                (profile_id,),
            ).fetchall()
            return [self._row_to_embedding(r) for r in rows]

    def get_consent_records(self, profile_id: str) -> list[ConsentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM consent_records WHERE profile_id = ? ORDER BY created_at DESC",
                (profile_id,),
            ).fetchall()
            return [self._row_to_consent(r) for r in rows]

    def upsert_remote_profile_bundle(
        self,
        *,
        profile: dict[str, Any],
        embeddings: list[dict[str, Any]],
        consents: list[dict[str, Any]],
    ) -> None:
        """Apply a downloaded cloud profile bundle idempotently to local storage."""
        pid = profile["id"]
        with self._lock:
            existing = self._conn.execute(
                "SELECT updated_at, sync_status, photo_id FROM profiles WHERE id = ?",
                (pid,),
            ).fetchone()

            remote_deleted = bool(profile.get("deleted_at"))
            remote_withdrawn = profile.get("consent_status") == "withdrawn"

            # Remote deletion or consent withdrawal always overrides stale local pending upserts
            if existing and not remote_deleted and not remote_withdrawn:
                if existing["sync_status"] == "deleted":
                    return
                local_dt = parse_iso_dt(existing["updated_at"])
                remote_dt = parse_iso_dt(profile.get("updated_at"))
                if local_dt and remote_dt and local_dt > remote_dt and existing["sync_status"] == "pending":
                    return

            self._conn.execute("BEGIN")
            try:
                self._conn.execute(
                    """
                    INSERT INTO profiles (
                        id, user_id, display_name, notes, model_version,
                        consent_status, is_active, version, sync_status,
                        deleted_at, created_at, updated_at,
                        photo_id, photo_storage_path, photo_nonce_b64, photo_aad_b64,
                        photo_key_id, photo_mime_type, photo_size_bytes, photo_sha256,
                        photo_consent_given, photo_consent_at, photo_deleted_at, photo_updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'synced', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        user_id = excluded.user_id,
                        display_name = excluded.display_name,
                        notes = excluded.notes,
                        model_version = excluded.model_version,
                        consent_status = excluded.consent_status,
                        is_active = excluded.is_active,
                        version = excluded.version,
                        sync_status = 'synced',
                        deleted_at = excluded.deleted_at,
                        updated_at = excluded.updated_at,
                        photo_id = excluded.photo_id,
                        photo_storage_path = excluded.photo_storage_path,
                        photo_nonce_b64 = excluded.photo_nonce_b64,
                        photo_aad_b64 = excluded.photo_aad_b64,
                        photo_key_id = excluded.photo_key_id,
                        photo_mime_type = excluded.photo_mime_type,
                        photo_size_bytes = excluded.photo_size_bytes,
                        photo_sha256 = excluded.photo_sha256,
                        photo_consent_given = excluded.photo_consent_given,
                        photo_consent_at = excluded.photo_consent_at,
                        photo_deleted_at = excluded.photo_deleted_at,
                        photo_updated_at = excluded.photo_updated_at
                    """,
                    (
                        pid,
                        profile["user_id"],
                        profile["display_name"],
                        profile.get("notes", ""),
                        profile["model_version"],
                        profile["consent_status"],
                        1 if profile.get("is_active", True) else 0,
                        int(profile.get("version", 1)),
                        profile.get("deleted_at"),
                        profile["created_at"],
                        profile["updated_at"],
                        profile.get("photo_id"),
                        profile.get("photo_storage_path"),
                        profile.get("photo_nonce_b64"),
                        profile.get("photo_aad_b64"),
                        profile.get("photo_key_id"),
                        profile.get("photo_mime_type"),
                        profile.get("photo_size_bytes"),
                        profile.get("photo_sha256"),
                        1 if profile.get("photo_consent_given", False) else 0,
                        profile.get("photo_consent_at"),
                        profile.get("photo_deleted_at"),
                        profile.get("photo_updated_at"),
                    ),
                )

                old_local_photo_id = existing["photo_id"] if existing else None
                new_remote_photo_id = profile.get("photo_id")
                if old_local_photo_id and old_local_photo_id != new_remote_photo_id:
                    self._remove_cached_photo_file(old_local_photo_id)
                if (
                    remote_deleted
                    or remote_withdrawn
                    or profile.get("photo_deleted_at") is not None
                    or not profile.get("photo_consent_given", False)
                ):
                    self._remove_cached_photo_file(new_remote_photo_id)

                if profile.get("deleted_at"):
                    self._conn.execute("DELETE FROM face_embeddings WHERE profile_id = ?", (pid,))
                    self._conn.execute(
                        "DELETE FROM sync_queue WHERE entity_type = 'profile' AND entity_id = ?",
                        (pid,),
                    )
                elif remote_withdrawn:
                    self._conn.execute(
                        "DELETE FROM sync_queue WHERE entity_type = 'profile' AND entity_id = ? AND operation = 'upsert'",
                        (pid,),
                    )
                else:
                    for emb in embeddings:
                        self._conn.execute(
                            """
                            INSERT INTO face_embeddings (
                                id, user_id, profile_id, sample_index, model_version,
                                embedding_dim, ciphertext_b64, nonce_b64, aad_b64,
                                key_id, embedding_hash, quality_score,
                                deleted_at, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(id) DO UPDATE SET
                                ciphertext_b64 = excluded.ciphertext_b64,
                                nonce_b64 = excluded.nonce_b64,
                                aad_b64 = excluded.aad_b64,
                                key_id = excluded.key_id,
                                deleted_at = excluded.deleted_at,
                                updated_at = excluded.updated_at
                            """,
                            (
                                emb["id"],
                                emb["user_id"],
                                emb["profile_id"],
                                int(emb.get("sample_index", 0)),
                                emb["model_version"],
                                int(emb.get("embedding_dim", 128)),
                                emb["ciphertext_b64"],
                                emb["nonce_b64"],
                                emb["aad_b64"],
                                emb["key_id"],
                                emb["embedding_hash"],
                                float(emb.get("quality_score", 1.0)),
                                emb.get("deleted_at"),
                                emb["created_at"],
                                emb["updated_at"],
                            ),
                        )

                for c in consents:
                    self._conn.execute(
                        """
                        INSERT INTO consent_records (
                            id, user_id, profile_id, consent_given, consent_version,
                            consent_text_hash, device_id, granted_at, withdrawn_at,
                            created_at, updated_at, photo_consent_given
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            consent_given = excluded.consent_given,
                            photo_consent_given = excluded.photo_consent_given,
                            withdrawn_at = excluded.withdrawn_at,
                            updated_at = excluded.updated_at
                        """,
                        (
                            c["id"],
                            c["user_id"],
                            c["profile_id"],
                            1 if c.get("consent_given", True) else 0,
                            c["consent_version"],
                            c["consent_text_hash"],
                            c["device_id"],
                            c["granted_at"],
                            c.get("withdrawn_at"),
                            c["created_at"],
                            c["updated_at"],
                            1 if c.get("photo_consent_given", False) else 0,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_profile_synced(self, profile_id: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE profiles
                SET sync_status = CASE WHEN deleted_at IS NULL THEN 'synced' ELSE 'deleted' END
                WHERE id = ?
                """,
                (profile_id,),
            )

    def get_pending_sync_queue(self, user_id: str | None = None) -> list[SyncQueueItem]:
        with self._lock:
            if user_id:
                rows = self._conn.execute(
                    "SELECT * FROM sync_queue WHERE user_id = ? ORDER BY id ASC",
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM sync_queue ORDER BY id ASC").fetchall()
            return [
                SyncQueueItem(
                    id=int(r["id"]),
                    user_id=r["user_id"],
                    entity_type=r["entity_type"],
                    entity_id=r["entity_id"],
                    operation=r["operation"],
                    payload_json=r["payload_json"],
                    attempts=int(r["attempts"]),
                    last_error=r["last_error"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    def remove_sync_queue_item(self, item_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sync_queue WHERE id = ?", (item_id,))

    def record_sync_queue_error(self, item_id: int, error: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sync_queue
                SET attempts = attempts + 1,
                    last_error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (error[:500], utc_now_iso(), item_id),
            )

    def upsert_device_cache(self, devices: list[dict[str, Any]], user_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.execute("DELETE FROM registered_devices WHERE user_id = ?", (user_id,))
                for d in devices:
                    self._conn.execute(
                        """
                        INSERT INTO registered_devices (
                            id, user_id, device_name, device_fingerprint_hash,
                            platform, app_version, is_authorized, revoked_at,
                            last_seen_at, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            d["id"],
                            d["user_id"],
                            d["device_name"],
                            d["device_fingerprint_hash"],
                            d["platform"],
                            d["app_version"],
                            1 if d.get("is_authorized", True) else 0,
                            d.get("revoked_at"),
                            d["last_seen_at"],
                            d["created_at"],
                            d["updated_at"],
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_devices(self, user_id: str | None = None) -> list[DeviceRecord]:
        with self._lock:
            if user_id:
                rows = self._conn.execute(
                    "SELECT * FROM registered_devices WHERE user_id = ? ORDER BY last_seen_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM registered_devices ORDER BY last_seen_at DESC"
                ).fetchall()
            return [
                DeviceRecord(
                    id=r["id"],
                    user_id=r["user_id"],
                    device_name=r["device_name"],
                    device_fingerprint_hash=r["device_fingerprint_hash"],
                    platform=r["platform"],
                    app_version=r["app_version"],
                    is_authorized=bool(r["is_authorized"]),
                    revoked_at=r["revoked_at"],
                    last_seen_at=r["last_seen_at"],
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    def set_sync_state(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, utc_now_iso()),
            )

    def get_sync_state(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM sync_state WHERE key = ?", (key,)
            ).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, json.dumps(value)),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM app_settings WHERE key = ?", (key,)
            ).fetchone()
            return json.loads(row["value"]) if row else default

    def is_offline_recognition_authorized(
        self,
        *,
        device_id: str,
        offline_policy_hours: int,
        device_fingerprint_hash: str | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Enforce documented offline authorization policy."""
        current = now or datetime.now(timezone.utc)
        devices = self.list_devices()
        for dev in devices:
            matches_device = dev.id == device_id or (
                bool(device_fingerprint_hash) and dev.device_fingerprint_hash == device_fingerprint_hash
            )
            if matches_device and not dev.is_authorized:
                return False, "This device was revoked online; offline recognition disabled."

        last_sync = self.get_sync_state("last_sync_at")
        if not last_sync:
            return True, "Offline local-only mode (no cloud sync yet)."

        last_dt = parse_iso_dt(last_sync)
        if not last_dt:
            return True, "Offline local mode."
        elapsed_hours = (current - last_dt).total_seconds() / 3600.0
        if elapsed_hours > offline_policy_hours:
            return (
                False,
                f"Offline authorization expired ({elapsed_hours:.1f}h > {offline_policy_hours}h). Reconnect to verify consent/revocation.",
            )
        return True, f"Offline authorized ({elapsed_hours:.1f}h / {offline_policy_hours}h window)."

    @staticmethod
    def _row_to_profile(r: sqlite3.Row) -> ProfileRecord:
        keys = set(r.keys())
        return ProfileRecord(
            id=r["id"],
            user_id=r["user_id"],
            display_name=r["display_name"],
            notes=r["notes"],
            model_version=r["model_version"],
            consent_status=r["consent_status"],
            is_active=bool(r["is_active"]),
            version=int(r["version"]),
            sync_status=r["sync_status"],
            deleted_at=r["deleted_at"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            sample_count=int(r["sample_count"]),
            photo_id=r["photo_id"] if "photo_id" in keys else None,
            photo_storage_path=r["photo_storage_path"] if "photo_storage_path" in keys else None,
            photo_nonce_b64=r["photo_nonce_b64"] if "photo_nonce_b64" in keys else None,
            photo_aad_b64=r["photo_aad_b64"] if "photo_aad_b64" in keys else None,
            photo_key_id=r["photo_key_id"] if "photo_key_id" in keys else None,
            photo_mime_type=r["photo_mime_type"] if "photo_mime_type" in keys else None,
            photo_size_bytes=r["photo_size_bytes"] if "photo_size_bytes" in keys else None,
            photo_sha256=r["photo_sha256"] if "photo_sha256" in keys else None,
            photo_consent_given=bool(r["photo_consent_given"]) if "photo_consent_given" in keys else False,
            photo_consent_at=r["photo_consent_at"] if "photo_consent_at" in keys else None,
            photo_deleted_at=r["photo_deleted_at"] if "photo_deleted_at" in keys else None,
            photo_updated_at=r["photo_updated_at"] if "photo_updated_at" in keys else None,
        )

    @staticmethod
    def _row_to_embedding(r: sqlite3.Row) -> EncryptedEmbeddingRecord:
        return EncryptedEmbeddingRecord(
            id=r["id"],
            user_id=r["user_id"],
            profile_id=r["profile_id"],
            sample_index=int(r["sample_index"]),
            model_version=r["model_version"],
            embedding_dim=int(r["embedding_dim"]),
            ciphertext_b64=r["ciphertext_b64"],
            nonce_b64=r["nonce_b64"],
            aad_b64=r["aad_b64"],
            key_id=r["key_id"],
            embedding_hash=r["embedding_hash"],
            quality_score=float(r["quality_score"]),
            deleted_at=r["deleted_at"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    @staticmethod
    def _row_to_consent(r: sqlite3.Row) -> ConsentRecord:
        keys = set(r.keys())
        return ConsentRecord(
            id=r["id"],
            user_id=r["user_id"],
            profile_id=r["profile_id"],
            consent_given=bool(r["consent_given"]),
            consent_version=r["consent_version"],
            consent_text_hash=r["consent_text_hash"],
            device_id=r["device_id"],
            granted_at=r["granted_at"],
            withdrawn_at=r["withdrawn_at"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            photo_consent_given=bool(r["photo_consent_given"]) if "photo_consent_given" in keys else False,
        )
