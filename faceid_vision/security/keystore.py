"""Windows DPAPI-backed local keystore for encryption keys, sessions, and device identity."""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import uuid

from faceid_vision.security.crypto import generate_dek, generate_key_id


DPAPI_ENTROPY = b"FaceID-Vision-Local-Keystore-v1"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_byte)),
    ]


class DPAPIProtector:
    """Protect and unprotect local secrets using Windows DPAPI (CryptProtectData)."""

    CRYPTPROTECT_UI_FORBIDDEN = 0x01

    def __init__(self, entropy: bytes = DPAPI_ENTROPY) -> None:
        self._entropy = entropy
        if os.name != "nt":
            raise RuntimeError("Windows DPAPI is only available on Windows hosts.")
        self._crypt32 = ctypes.windll.crypt32
        self._kernel32 = ctypes.windll.kernel32

    @staticmethod
    def _to_blob(data: bytes) -> tuple[_DataBlob, ctypes.Array]:
        buf = (ctypes.c_byte * len(data)).from_buffer_copy(data)
        blob = _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
        return blob, buf

    def protect(self, plaintext: bytes) -> bytes:
        """Encrypt bytes for the current Windows user account via DPAPI."""
        in_blob, _in_buf = self._to_blob(plaintext)
        ent_blob, _ent_buf = self._to_blob(self._entropy)
        out_blob = _DataBlob()

        ok = self._crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            "FaceID Vision Secret",
            ctypes.byref(ent_blob),
            None,
            None,
            self.CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise ctypes.WinError()
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            self._kernel32.LocalFree(out_blob.pbData)

    def unprotect(self, protected: bytes) -> bytes:
        """Decrypt DPAPI-protected bytes for the current Windows user account."""
        in_blob, _in_buf = self._to_blob(protected)
        ent_blob, _ent_buf = self._to_blob(self._entropy)
        out_blob = _DataBlob()

        ok = self._crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            ctypes.byref(ent_blob),
            None,
            None,
            self.CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise ctypes.WinError()
        try:
            return ctypes.string_at(out_blob.pbData, out_blob.cbData)
        finally:
            self._kernel32.LocalFree(out_blob.pbData)


@dataclass(frozen=True, slots=True)
class DeviceIdentity:
    """Stable local device metadata."""

    device_id: str
    device_name: str
    device_fingerprint_hash: str
    platform_name: str


def _compute_machine_fingerprint_hash() -> str:
    """Compute a privacy-preserving SHA-256 device fingerprint hash."""
    parts = [
        platform.node(),
        platform.machine(),
        platform.system(),
        str(uuid.getnode()),
    ]
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SOFTWARE\Microsoft\Cryptography",
            ) as key:
                machine_guid, _ = winreg.QueryValueEx(key, "MachineGuid")
                parts.append(str(machine_guid))
        except OSError:
            pass
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class LocalKeyStore:
    """Stores DEK, auth session, and device identity encrypted under Windows DPAPI."""

    def __init__(self, keystore_dir: Path, protector: DPAPIProtector | None = None) -> None:
        self.keystore_dir = Path(keystore_dir)
        self.keystore_dir.mkdir(parents=True, exist_ok=True)
        self._protector = protector or DPAPIProtector()
        self._dek_file = self.keystore_dir / "dek.dpapi"
        self._session_file = self.keystore_dir / "session.dpapi"
        self._device_file = self.keystore_dir / "device.dpapi"

    def _write_dpapi_json(self, path: Path, payload: dict) -> None:
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        protected = self._protector.protect(raw)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(protected)
        tmp.replace(path)

    def _read_dpapi_json(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        protected = path.read_bytes()
        raw = self._protector.unprotect(protected)
        return json.loads(raw.decode("utf-8"))

    def load_dek(self) -> tuple[str, bytes] | None:
        """Load the DPAPI-protected Data Encryption Key, if provisioned."""
        data = self._read_dpapi_json(self._dek_file)
        if not data:
            return None
        return str(data["key_id"]), base64.b64decode(data["dek_b64"])

    def save_dek(self, key_id: str, dek: bytes) -> None:
        """Persist a Data Encryption Key protected by Windows DPAPI."""
        if len(dek) != 32:
            raise ValueError("DEK must be 32 bytes.")
        self._write_dpapi_json(
            self._dek_file,
            {
                "key_id": key_id,
                "dek_b64": base64.b64encode(dek).decode("ascii"),
            },
        )

    def get_or_create_dek(self) -> tuple[str, bytes]:
        """Load the existing DEK or generate and DPAPI-protect a new one."""
        loaded = self.load_dek()
        if loaded is not None:
            return loaded
        key_id = generate_key_id()
        dek = generate_dek()
        self.save_dek(key_id, dek)
        return key_id, dek

    def save_session(self, session_data: dict) -> None:
        """Store Supabase session tokens protected by Windows DPAPI."""
        self._write_dpapi_json(self._session_file, session_data)

    def load_session(self) -> dict | None:
        """Load DPAPI-protected Supabase session tokens."""
        return self._read_dpapi_json(self._session_file)

    def clear_session(self) -> None:
        """Delete locally cached session tokens."""
        self._session_file.unlink(missing_ok=True)

    def get_or_create_device_identity(self) -> DeviceIdentity:
        """Load or create persistent device identity protected by Windows DPAPI."""
        existing = self._read_dpapi_json(self._device_file)
        if existing:
            return DeviceIdentity(
                device_id=existing["device_id"],
                device_name=existing["device_name"],
                device_fingerprint_hash=existing["device_fingerprint_hash"],
                platform_name=existing["platform_name"],
            )

        identity = DeviceIdentity(
            device_id=str(uuid.uuid4()),
            device_name=socket.gethostname() or "Windows-PC",
            device_fingerprint_hash=_compute_machine_fingerprint_hash(),
            platform_name=f"{platform.system()} {platform.release()}",
        )
        self._write_dpapi_json(
            self._device_file,
            {
                "device_id": identity.device_id,
                "device_name": identity.device_name,
                "device_fingerprint_hash": identity.device_fingerprint_hash,
                "platform_name": identity.platform_name,
            },
        )
        return identity
