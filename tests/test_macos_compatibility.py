"""macOS compatibility, Apple Keychain, AVFoundation, and cross-OS sync tests."""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import numpy as np

from faceid_vision.cloud.sync_engine import SyncEngine
from faceid_vision.config import PROJECT_ROOT
from faceid_vision.security.keystore import (
    AppleKeychainSecretBackend,
    DPAPISecretBackend,
    LocalKeyStore,
)
from faceid_vision.storage.database import BiometricDatabase
from faceid_vision.utils.platform_info import default_app_data_dir, get_platform_info
from faceid_vision.vision.pipeline import configure_opencv_runtime
from faceid_vision.workers.camera_worker import preferred_camera_backends
from tests.test_sync_engine import _FakeCloudGateway, _InMemoryCloudBackend


class _InMemorySecurityCLI:
    """Test double emulating macOS /usr/bin/security generic-password commands."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}
        self.invocations: list[tuple[list[str], str | None]] = []

    def __call__(self, args: list[str], input: str | None = None, **_kwargs) -> subprocess.CompletedProcess:
        self.invocations.append((list(args), input))
        if "-i" in args and input:
            # Parse: add-generic-password -U -a "<slot>" -s "<svc>" -w "<b64>"
            parts = input.strip().split()
            slot = parts[parts.index("-a") + 1].strip('"')
            svc = parts[parts.index("-s") + 1].strip('"')
            val = parts[parts.index("-w") + 1].strip('"')
            self.items[(svc, slot)] = val
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        subcmd = args[1] if len(args) > 1 else ""
        slot = args[args.index("-a") + 1]
        svc = args[args.index("-s") + 1]
        if subcmd == "find-generic-password":
            if (svc, slot) not in self.items:
                return subprocess.CompletedProcess(args, 44, stdout="", stderr="SecKeychainSearchCopyNext: The specified item could not be found in the keychain.")
            return subprocess.CompletedProcess(args, 0, stdout=self.items[(svc, slot)] + "\n", stderr="")
        if subcmd == "delete-generic-password":
            if (svc, slot) not in self.items:
                return subprocess.CompletedProcess(args, 44, stdout="", stderr="The specified item could not be found in the keychain.")
            del self.items[(svc, slot)]
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="Unknown command")


def test_platform_detection_and_directories() -> None:
    mac_arm = get_platform_info(system_override="Darwin", machine_override="arm64", release_override="24.1.0")
    assert mac_arm.is_macos is True
    assert mac_arm.is_apple_silicon is True
    assert mac_arm.keystore_backend_name == "Apple Keychain"
    assert mac_arm.camera_backend_label == "AVFoundation"
    assert "Apple Silicon ARM64" in mac_arm.display_label

    mac_intel = get_platform_info(system_override="Darwin", machine_override="x86_64", release_override="23.6.0")
    assert mac_intel.is_macos is True
    assert mac_intel.is_apple_silicon is False
    assert "Intel x86_64" in mac_intel.display_label

    win_x64 = get_platform_info(system_override="Windows", machine_override="AMD64", release_override="11")
    assert win_x64.is_windows is True
    assert win_x64.keystore_backend_name == "Windows DPAPI"
    assert win_x64.camera_backend_label == "DirectShow"

    fake_home = Path("/Users/tester")
    assert default_app_data_dir(PROJECT_ROOT, platform_info=mac_arm, home_dir=fake_home) == (
        fake_home / "Library" / "Application Support" / "FaceID-Vision"
    )
    assert default_app_data_dir(PROJECT_ROOT, platform_info=win_x64, home_dir=fake_home) == (
        PROJECT_ROOT / "data"
    )


def test_apple_keychain_backend_and_stdin_secret_isolation(tmp_path: Path) -> None:
    cli = _InMemorySecurityCLI()
    backend = AppleKeychainSecretBackend(service_scope="unit-test", runner=cli)
    ks = LocalKeyStore(tmp_path / "mac_ks", backend=backend)

    assert ks.backend_name == "Apple Keychain"
    key_id, dek = ks.get_or_create_dek()
    assert len(dek) == 32

    # Verify secret was passed via stdin (-i) and NOT leaked in process argv
    add_calls = [inv for inv in cli.invocations if "-i" in inv[0]]
    assert len(add_calls) == 1
    argv, stdin_cmd = add_calls[0]
    assert "-w" not in argv
    assert stdin_cmd is not None and "add-generic-password" in stdin_cmd

    # No plaintext .dpapi or key files created on disk when using Keychain
    assert list((tmp_path / "mac_ks").iterdir()) == []

    ks2 = LocalKeyStore(tmp_path / "mac_ks", backend=backend)
    assert ks2.get_or_create_dek() == (key_id, dek)

    ks.save_session({"access_token": "tok-mac", "refresh_token": "ref-mac"})
    assert ks2.load_session() == {"access_token": "tok-mac", "refresh_token": "ref-mac"}
    ks2.clear_session()
    assert ks.load_session() is None


def test_windows_to_macos_cross_platform_profile_and_photo_recovery(tmp_path: Path) -> None:
    backend = _InMemoryCloudBackend()
    uid = "cross-os-user-1"
    passphrase = "Windows-To-MacOS-Recovery-2026!"

    # Windows device enrolls profile + encrypted photo and provisions vault
    win_ks = LocalKeyStore(tmp_path / "win_ks", backend=DPAPISecretBackend(tmp_path / "win_ks"))
    kid, dek_win = win_ks.get_or_create_dek()
    win_dev = win_ks.get_or_create_device_identity()
    win_db = BiometricDatabase(tmp_path / "win.db", photo_cache_dir=tmp_path / "win_photos")
    win_gw = _FakeCloudGateway(backend, uid, "cross@example.com")
    win_sync = SyncEngine(db=win_db, keystore=win_ks, gateway=win_gw)

    vec = np.ones(128, dtype=np.float32) / np.sqrt(128.0)
    raw_jpeg = b"\xff\xd8\xff\xe0windows-enrolled-photo"
    prof = win_db.enroll_profile(
        user_id=uid,
        display_name="Cross OS User",
        embeddings=[vec],
        quality_scores=[0.94],
        dek=dek_win,
        key_id=kid,
        device_id=win_dev.device_id,
        consent_given=True,
        photo_bytes=raw_jpeg,
        photo_consent_given=True,
    )
    win_sync.provision_recovery_key(passphrase)
    assert win_sync.sync_now().ok is True

    # macOS device using Apple Keychain restores DEK and decrypts embeddings + photo
    mac_cli = _InMemorySecurityCLI()
    mac_ks = LocalKeyStore(
        tmp_path / "mac_ks",
        backend=AppleKeychainSecretBackend(service_scope="mac-dev", runner=mac_cli),
    )
    mac_db = BiometricDatabase(tmp_path / "mac.db", photo_cache_dir=tmp_path / "mac_photos")
    mac_gw = _FakeCloudGateway(backend, uid, "cross@example.com")
    mac_sync = SyncEngine(db=mac_db, keystore=mac_ks, gateway=mac_gw)

    assert mac_sync.restore_recovery_key(passphrase) == kid
    assert mac_sync.sync_now().ok is True
    _, dek_mac = mac_ks.get_or_create_dek()
    assert dek_mac == dek_win

    gallery = mac_db.load_active_recognition_gallery(dek=dek_mac, user_id=uid, key_id=kid)
    assert len(gallery) == 1
    np.testing.assert_allclose(gallery[0].embeddings[0], vec, atol=1e-6)
    assert mac_db.load_decrypted_profile_photo(prof.id, dek=dek_mac, key_id=kid) == raw_jpeg

    win_db.close()
    mac_db.close()


def test_macos_camera_backend_and_apple_silicon_opencv_tuning() -> None:
    mac_arm = get_platform_info(system_override="Darwin", machine_override="arm64", release_override="24.1")
    win = get_platform_info(system_override="Windows", machine_override="AMD64", release_override="11")

    assert preferred_camera_backends(mac_arm)[0] == cv2.CAP_AVFOUNDATION
    assert preferred_camera_backends(win)[0] == cv2.CAP_DSHOW

    tuning = configure_opencv_runtime(mac_arm)
    assert tuning["optimized"] is True
    assert tuning["opencl"] is False
    assert 2 <= int(tuning["threads"]) <= 6


def test_macos_setup_script_lf_and_commands() -> None:
    setup_sh = PROJECT_ROOT / "scripts" / "setup.sh"
    raw = setup_sh.read_bytes()
    assert b"\r\n" not in raw, "scripts/setup.sh must use LF line endings for bash on macOS"
    text = raw.decode("utf-8")
    assert "scripts/download_models.py" in text
    assert "requirements.txt" in text
    assert "certifi" in text
    assert "SSL_CERT_FILE" in text
    assert "pytest" in text
