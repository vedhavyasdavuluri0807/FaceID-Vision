"""Supabase Python SDK gateway using email/password auth and RLS (no service-role key)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import time
from typing import Any, Protocol

from supabase import Client, create_client

from faceid_vision import __version__
from faceid_vision.security.crypto import WrappedKeyEnvelope
from faceid_vision.security.keystore import DeviceIdentity


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class AuthSession:
    """Authenticated Supabase user session."""

    user_id: str
    email: str
    access_token: str
    refresh_token: str
    expires_at: int | None = None


class CloudGateway(Protocol):
    """Abstract cloud gateway implemented by SupabaseGateway and test doubles."""

    def is_authenticated(self) -> bool: ...
    def current_user_id(self) -> str | None: ...
    def current_user_email(self) -> str | None: ...
    def sign_in(self, email: str, password: str) -> AuthSession: ...
    def sign_up(self, email: str, password: str) -> AuthSession | None: ...
    def restore_session(self, access_token: str, refresh_token: str) -> AuthSession | None: ...
    def sign_out(self) -> None: ...
    def set_device_context(self, device: DeviceIdentity) -> None: ...
    def upsert_device(self, device: DeviceIdentity, app_version: str) -> dict[str, Any]: ...
    def list_devices(self) -> list[dict[str, Any]]: ...
    def revoke_device(self, device_id: str) -> None: ...
    def fetch_key_vault(self) -> WrappedKeyEnvelope | None: ...
    def upsert_key_vault(self, envelope: WrappedKeyEnvelope) -> None: ...
    def upsert_profile(self, row: dict[str, Any]) -> None: ...
    def upsert_embeddings(self, rows: list[dict[str, Any]]) -> None: ...
    def upsert_consents(self, rows: list[dict[str, Any]]) -> None: ...
    def soft_delete_profile(self, profile_id: str, deleted_at: str) -> None: ...
    def fetch_profiles(self) -> list[dict[str, Any]]: ...
    def fetch_embeddings(self) -> list[dict[str, Any]]: ...
    def fetch_consents(self) -> list[dict[str, Any]]: ...
    def upsert_sync_metadata(
        self,
        *,
        device_id: str,
        model_version: str,
        sync_status: str,
        last_error: str | None = None,
    ) -> None: ...
    def upload_encrypted_photo(self, storage_path: str, ciphertext_bytes: bytes) -> None: ...
    def download_encrypted_photo(self, storage_path: str) -> bytes: ...
    def delete_encrypted_photo(self, storage_path: str) -> None: ...
    def list_user_photos(self, folder: str) -> list[dict[str, Any]]: ...


class SupabaseGateway:
    """Supabase client operating strictly with publishable/anon key and user JWT (RLS)."""

    def __init__(
        self,
        url: str,
        publishable_key: str,
        storage_bucket: str = "FaceID-Visionimages",
    ) -> None:
        if not url or not publishable_key:
            raise ValueError("Supabase URL and publishable key are required.")
        self.url = url.strip()
        self.publishable_key = publishable_key.strip()
        self.storage_bucket = storage_bucket.strip() or "FaceID-Visionimages"
        self._client: Client = create_client(self.url, self.publishable_key)
        self._session: AuthSession | None = None
        self._client.auth.on_auth_state_change(self._on_auth_state_change)

    def _on_auth_state_change(self, event: str, session: Any) -> None:
        if session is None:
            if event == "SIGNED_OUT":
                self._session = None
            return
        user = getattr(session, "user", None)
        if user is not None:
            self._session = AuthSession(
                user_id=str(user.id),
                email=str(getattr(user, "email", "") or ""),
                access_token=str(session.access_token),
                refresh_token=str(session.refresh_token),
                expires_at=getattr(session, "expires_at", None),
            )

    @staticmethod
    def _extract_session(response: Any) -> AuthSession | None:
        session = getattr(response, "session", None)
        user = getattr(response, "user", None) or (getattr(session, "user", None) if session else None)
        if not session or not user:
            return None
        return AuthSession(
            user_id=str(user.id),
            email=str(getattr(user, "email", "") or ""),
            access_token=str(session.access_token),
            refresh_token=str(session.refresh_token),
            expires_at=getattr(session, "expires_at", None),
        )

    def is_authenticated(self) -> bool:
        return self._session is not None

    def current_user_id(self) -> str | None:
        return self._session.user_id if self._session else None

    def current_user_email(self) -> str | None:
        return self._session.email if self._session else None

    def sign_in(self, email: str, password: str) -> AuthSession:
        resp = self._client.auth.sign_in_with_password(
            {"email": email.strip(), "password": password}
        )
        auth_session = self._extract_session(resp)
        if auth_session is None:
            raise RuntimeError("Authentication succeeded but no session was returned.")
        self._session = auth_session
        return auth_session

    def sign_up(self, email: str, password: str) -> AuthSession | None:
        resp = self._client.auth.sign_up({"email": email.strip(), "password": password})
        auth_session = self._extract_session(resp)
        if auth_session is not None:
            self._session = auth_session
        return auth_session

    def restore_session(self, access_token: str, refresh_token: str) -> AuthSession | None:
        resp = self._client.auth.set_session(access_token, refresh_token)
        auth_session = self._extract_session(resp)
        self._session = auth_session
        return auth_session

    def sign_out(self) -> None:
        try:
            self._client.auth.sign_out()
        finally:
            self._session = None

    def _require_user_id(self) -> str:
        if not self._session:
            raise PermissionError("User must be signed in to access Supabase.")
        return self._session.user_id

    def set_device_context(self, device: DeviceIdentity) -> None:
        """Attach device identity headers for server-side PostgREST RLS verification."""
        self._client.options.headers["x-device-id"] = device.device_id
        self._client.options.headers["x-device-fingerprint"] = device.device_fingerprint_hash
        self._client._postgrest = None
        self._client._storage = None

    def upsert_device(
        self,
        device: DeviceIdentity,
        app_version: str = __version__,
    ) -> dict[str, Any]:
        uid = self._require_user_id()
        now = _utc_now_iso()
        self.set_device_context(device)
        existing = (
            self._client.table("registered_devices")
            .select("*")
            .eq("user_id", uid)
            .eq("device_fingerprint_hash", device.device_fingerprint_hash)
            .execute()
        )
        rows = existing.data or []
        if rows:
            row = rows[0]
            # Update effective device ID header to matched cloud device row
            self._client.options.headers["x-device-id"] = str(row["id"])
            self._client._postgrest = None
            self._client._storage = None
            if not row.get("is_authorized", True) or row.get("revoked_at"):
                return row
            updated = (
                self._client.table("registered_devices")
                .update(
                    {
                        "device_name": device.device_name,
                        "platform": device.platform_name,
                        "app_version": app_version,
                        "last_seen_at": now,
                    }
                )
                .eq("id", row["id"])
                .execute()
            )
            return (updated.data or [row])[0]

        payload = {
            "id": device.device_id,
            "user_id": uid,
            "device_name": device.device_name,
            "device_fingerprint_hash": device.device_fingerprint_hash,
            "platform": device.platform_name,
            "app_version": app_version,
            "is_authorized": True,
            "last_seen_at": now,
        }
        inserted = self._client.table("registered_devices").insert(payload).execute()
        return (inserted.data or [payload])[0]

    def list_devices(self) -> list[dict[str, Any]]:
        uid = self._require_user_id()
        resp = (
            self._client.table("registered_devices")
            .select("*")
            .eq("user_id", uid)
            .order("last_seen_at", desc=True)
            .execute()
        )
        return list(resp.data or [])

    def revoke_device(self, device_id: str) -> None:
        uid = self._require_user_id()
        now = _utc_now_iso()
        (
            self._client.table("registered_devices")
            .update({"is_authorized": False, "revoked_at": now})
            .eq("user_id", uid)
            .eq("id", device_id)
            .execute()
        )

    def fetch_key_vault(self) -> WrappedKeyEnvelope | None:
        uid = self._require_user_id()
        resp = (
            self._client.table("user_key_vault")
            .select("*")
            .eq("user_id", uid)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            return None
        r = rows[0]
        return WrappedKeyEnvelope(
            key_id=r["key_id"],
            kdf_algorithm=r["kdf_algorithm"],
            kdf_iterations=int(r["kdf_iterations"]),
            kdf_salt_b64=r["kdf_salt_b64"],
            wrapped_dek_b64=r["wrapped_dek_b64"],
            wrap_nonce_b64=r["wrap_nonce_b64"],
            key_check_b64=r["key_check_b64"],
        )

    def upsert_key_vault(self, envelope: WrappedKeyEnvelope) -> None:
        uid = self._require_user_id()
        payload = {
            "user_id": uid,
            "key_id": envelope.key_id,
            "kdf_algorithm": envelope.kdf_algorithm,
            "kdf_iterations": envelope.kdf_iterations,
            "kdf_salt_b64": envelope.kdf_salt_b64,
            "wrapped_dek_b64": envelope.wrapped_dek_b64,
            "wrap_nonce_b64": envelope.wrap_nonce_b64,
            "key_check_b64": envelope.key_check_b64,
        }
        self._client.table("user_key_vault").upsert(payload, on_conflict="user_id").execute()

    def upsert_profile(self, row: dict[str, Any]) -> None:
        self._require_user_id()
        self._client.table("profiles").upsert(row, on_conflict="id").execute()

    def upsert_embeddings(self, rows: list[dict[str, Any]]) -> None:
        self._require_user_id()
        if not rows:
            return
        self._client.table("face_embeddings").upsert(rows, on_conflict="id").execute()

    def upsert_consents(self, rows: list[dict[str, Any]]) -> None:
        self._require_user_id()
        if not rows:
            return
        self._client.table("consent_records").upsert(rows, on_conflict="id").execute()

    def soft_delete_profile(self, profile_id: str, deleted_at: str) -> None:
        uid = self._require_user_id()
        (
            self._client.table("face_embeddings")
            .delete()
            .eq("user_id", uid)
            .eq("profile_id", profile_id)
            .execute()
        )
        (
            self._client.table("profiles")
            .update(
                {
                    "is_active": False,
                    "consent_status": "withdrawn",
                    "deleted_at": deleted_at,
                }
            )
            .eq("user_id", uid)
            .eq("id", profile_id)
            .execute()
        )

    def fetch_profiles(self) -> list[dict[str, Any]]:
        uid = self._require_user_id()
        resp = self._client.table("profiles").select("*").eq("user_id", uid).execute()
        return list(resp.data or [])

    def fetch_embeddings(self) -> list[dict[str, Any]]:
        uid = self._require_user_id()
        resp = self._client.table("face_embeddings").select("*").eq("user_id", uid).execute()
        return list(resp.data or [])

    def fetch_consents(self) -> list[dict[str, Any]]:
        uid = self._require_user_id()
        resp = self._client.table("consent_records").select("*").eq("user_id", uid).execute()
        return list(resp.data or [])

    def upsert_sync_metadata(
        self,
        *,
        device_id: str,
        model_version: str,
        sync_status: str,
        last_error: str | None = None,
    ) -> None:
        uid = self._require_user_id()
        now = _utc_now_iso()
        payload = {
            "user_id": uid,
            "device_id": device_id,
            "last_sync_at": now,
            "last_pulled_cursor": now,
            "last_pushed_cursor": now,
            "model_version": model_version,
            "sync_status": sync_status,
            "last_error": last_error,
        }
        self._client.table("sync_metadata").upsert(
            payload, on_conflict="user_id,device_id"
        ).execute()

    def upload_encrypted_photo(self, storage_path: str, ciphertext_bytes: bytes) -> None:
        self._require_user_id()
        self._client.storage.from_(self.storage_bucket).upload(
            storage_path,
            ciphertext_bytes,
            file_options={
                "content-type": "application/octet-stream",
                "cache-control": "0",
                "upsert": "true",
            },
        )

    def download_encrypted_photo(self, storage_path: str) -> bytes:
        self._require_user_id()
        return self._client.storage.from_(self.storage_bucket).download(
            storage_path,
            query_params={"ts": str(time.time_ns())},
        )

    def delete_encrypted_photo(self, storage_path: str) -> None:
        self._require_user_id()
        if not storage_path:
            return
        self._client.storage.from_(self.storage_bucket).remove([storage_path])

    def list_user_photos(self, folder: str) -> list[dict[str, Any]]:
        self._require_user_id()
        return list(self._client.storage.from_(self.storage_bucket).list(path=folder) or [])
