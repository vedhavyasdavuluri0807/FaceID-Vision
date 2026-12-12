"""Cross-platform local keystore using Windows DPAPI or Apple Keychain."""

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
import re
import socket
import subprocess
import sys
from typing import Callable, Protocol
import uuid

from faceid_vision.security.crypto import generate_dek, generate_key_id
from faceid_vision.utils.platform_info import get_platform_info


DPAPI_ENTROPY = b"FaceID-Vision-Local-Keystore-v1"
KEYCHAIN_SERVICE_PREFIX = "com.faceid-vision.keystore"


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


class SecretBackend(Protocol):
    """OS-native secure secret storage backend."""

    @property
    def backend_name(self) -> str: ...
    def save_secret(self, slot: str, plaintext: bytes) -> None: ...
    def load_secret(self, slot: str) -> bytes | None: ...
    def delete_secret(self, slot: str) -> None: ...


class DPAPISecretBackend:
    """Stores Windows DPAPI-sealed blobs on disk per secret slot."""

    def __init__(self, keystore_dir: Path, protector: DPAPIProtector | None = None) -> None:
        self.keystore_dir = Path(keystore_dir)
        self.keystore_dir.mkdir(parents=True, exist_ok=True)
        self._protector = protector or DPAPIProtector()

    @property
    def backend_name(self) -> str:
        return "Windows DPAPI"

    def _slot_path(self, slot: str) -> Path:
        return self.keystore_dir / f"{slot}.dpapi"

    def save_secret(self, slot: str, plaintext: bytes) -> None:
        path = self._slot_path(slot)
        protected = self._protector.protect(plaintext)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(protected)
        tmp.replace(path)

    def load_secret(self, slot: str) -> bytes | None:
        path = self._slot_path(slot)
        if not path.exists():
            return None
        return self._protector.unprotect(path.read_bytes())

    def delete_secret(self, slot: str) -> None:
        self._slot_path(slot).unlink(missing_ok=True)


class AppleKeychainSecretBackend:
    """Stores secrets inside the macOS user Keychain via /usr/bin/security (no plaintext files)."""

    ERR_SEC_ITEM_NOT_FOUND = 44

    def __init__(
        self,
        service_scope: str = "default",
        runner: Callable[..., subprocess.CompletedProcess] | None = None,
        security_bin: str = "/usr/bin/security",
    ) -> None:
        self.service_name = f"{KEYCHAIN_SERVICE_PREFIX}.{service_scope}"
        self._runner = runner or subprocess.run
        self._security_bin = security_bin

    @property
    def backend_name(self) -> str:
        return "Apple Keychain"

    def save_secret(self, slot: str, plaintext: bytes) -> None:
        # Base64 contains only [A-Za-z0-9+/=] and is passed via stdin (-i) so it never appears in ps argv
        encoded = base64.b64encode(plaintext).decode("ascii")
        cmd = f'add-generic-password -U -a "{slot}" -s "{self.service_name}" -w "{encoded}"\n'
        proc = self._runner(
            [self._security_bin, "-i"],
            input=cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Apple Keychain write failed for '{slot}': {proc.stderr.strip() or proc.stdout.strip()}"
            )

    def load_secret(self, slot: str) -> bytes | None:
        proc = self._runner(
            [
                self._security_bin,
                "find-generic-password",
                "-a",
                slot,
                "-s",
                self.service_name,
                "-w",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == self.ERR_SEC_ITEM_NOT_FOUND:
            return None
        if proc.returncode != 0:
            stderr = (proc.stderr or "").lower()
            if "could not be found" in stderr:
                return None
            raise RuntimeError(
                f"Apple Keychain read failed for '{slot}': {(proc.stderr or '').strip()}"
            )
        raw_b64 = (proc.stdout or "").strip()
        if not raw_b64:
            return None
        return base64.b64decode(raw_b64)

    def delete_secret(self, slot: str) -> None:
        proc = self._runner(
            [
                self._security_bin,
                "delete-generic-password",
                "-a",
                slot,
                "-s",
                self.service_name,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode not in (0, self.ERR_SEC_ITEM_NOT_FOUND):
            stderr = (proc.stderr or "").lower()
            if "could not be found" not in stderr:
                raise RuntimeError(
                    f"Apple Keychain delete failed for '{slot}': {(proc.stderr or '').strip()}"
                )


def create_default_secret_backend(keystore_dir: Path) -> SecretBackend:
    """Select the native secret storage backend for the current OS."""
    info = get_platform_info()
    if info.is_windows:
        return DPAPISecretBackend(keystore_dir)
    if info.is_macos:
        scope = hashlib.sha256(str(Path(keystore_dir).resolve()).encode("utf-8")).hexdigest()[:12]
        return AppleKeychainSecretBackend(service_scope=scope)
    raise RuntimeError(
        f"Unsupported OS '{info.system_raw}' for native secret protection. Windows DPAPI or Apple Keychain required."
    )


@dataclass(frozen=True, slots=True)
class DeviceIdentity:
    """Stable local device metadata."""

    device_id: str
    device_name: str
    device_fingerprint_hash: str
    platform_name: str


def _read_macos_hardware_uuid() -> str | None:
    """Query IOPlatformUUID on macOS using /usr/sbin/ioreg."""
    try:
        proc = subprocess.run(
            ["/usr/sbin/ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            m = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', proc.stdout)
            if m:
                return m.group(1).strip()
    except OSError:
        pass
    return None


def _compute_machine_fingerprint_hash() -> str:
    """Compute a privacy-preserving SHA-256 device fingerprint hash across Windows & macOS."""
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
    elif sys.platform == "darwin":
        hw_uuid = _read_macos_hardware_uuid()
        if hw_uuid:
            parts.append(hw_uuid)
    raw = "|".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class LocalKeyStore:
    """Stores DEK, auth session, and device identity using Windows DPAPI or Apple Keychain."""

    def __init__(
        self,
        keystore_dir: Path,
        protector: DPAPIProtector | None = None,
        backend: SecretBackend | None = None,
    ) -> None:
        self.keystore_dir = Path(keystore_dir)
        self.keystore_dir.mkdir(parents=True, exist_ok=True)
        if backend is not None:
            self._backend = backend
        elif protector is not None:
            self._backend = DPAPISecretBackend(self.keystore_dir, protector=protector)
        else:
            self._backend = create_default_secret_backend(self.keystore_dir)

    @property
    def backend_name(self) -> str:
        return self._backend.backend_name

    def _write_secret_json(self, slot: str, payload: dict) -> None:
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self._backend.save_secret(slot, raw)

    def _read_secret_json(self, slot: str) -> dict | None:
        raw = self._backend.load_secret(slot)
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    def load_dek(self) -> tuple[str, bytes] | None:
        """Load the protected Data Encryption Key, if provisioned."""
        data = self._read_secret_json("dek")
        if not data:
            return None
        return str(data["key_id"]), base64.b64decode(data["dek_b64"])

    def save_dek(self, key_id: str, dek: bytes) -> None:
        """Persist a Data Encryption Key in the OS native keystore."""
        if len(dek) != 32:
            raise ValueError("DEK must be 32 bytes.")
        self._write_secret_json(
            "dek",
            {
                "key_id": key_id,
                "dek_b64": base64.b64encode(dek).decode("ascii"),
            },
        )

    def get_or_create_dek(self) -> tuple[str, bytes]:
        """Load the existing DEK or generate and securely store a new one."""
        loaded = self.load_dek()
        if loaded is not None:
            return loaded
        key_id = generate_key_id()
        dek = generate_dek()
        self.save_dek(key_id, dek)
        return key_id, dek

    def save_session(self, session_data: dict) -> None:
        """Store Supabase session tokens in the OS native keystore."""
        self._write_secret_json("session", session_data)

    def load_session(self) -> dict | None:
        """Load protected Supabase session tokens."""
        return self._read_secret_json("session")

    def clear_session(self) -> None:
        """Delete locally cached session tokens."""
        self._backend.delete_secret("session")

    def get_or_create_device_identity(self) -> DeviceIdentity:
        """Load or create persistent device identity protected by OS native keystore."""
        existing = self._read_secret_json("device")
        if existing:
            return DeviceIdentity(
                device_id=existing["device_id"],
                device_name=existing["device_name"],
                device_fingerprint_hash=existing["device_fingerprint_hash"],
                platform_name=existing["platform_name"],
            )

        p_info = get_platform_info()
        fallback_name = "Mac" if p_info.is_macos else "Windows-PC"
        identity = DeviceIdentity(
            device_id=str(uuid.uuid4()),
            device_name=socket.gethostname() or fallback_name,
            device_fingerprint_hash=_compute_machine_fingerprint_hash(),
            platform_name=p_info.display_label,
        )
        self._write_secret_json(
            "device",
            {
                "device_id": identity.device_id,
                "device_name": identity.device_name,
                "device_fingerprint_hash": identity.device_fingerprint_hash,
                "platform_name": identity.platform_name,
            },
        )
        return identity
