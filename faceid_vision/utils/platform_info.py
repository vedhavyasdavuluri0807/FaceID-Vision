"""Cross-platform OS, CPU architecture, and directory resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys


@dataclass(frozen=True, slots=True)
class PlatformInfo:
    """Normalized host operating system and CPU architecture capabilities."""

    os_name: str  # 'windows', 'macos', 'linux'
    system_raw: str
    arch: str  # 'arm64', 'x86_64', etc.
    release: str

    @property
    def is_windows(self) -> bool:
        return self.os_name == "windows"

    @property
    def is_macos(self) -> bool:
        return self.os_name == "macos"

    @property
    def is_apple_silicon(self) -> bool:
        return self.is_macos and self.arch in ("arm64", "aarch64")

    @property
    def keystore_backend_name(self) -> str:
        if self.is_windows:
            return "Windows DPAPI"
        if self.is_macos:
            return "Apple Keychain"
        return "Local Keystore"

    @property
    def keystore_short_badge(self) -> str:
        if self.is_windows:
            return "DPAPI"
        if self.is_macos:
            return "Keychain"
        return "Keystore"

    @property
    def camera_backend_label(self) -> str:
        if self.is_windows:
            return "DirectShow"
        if self.is_macos:
            return "AVFoundation"
        return "Default"

    @property
    def display_label(self) -> str:
        if self.is_macos:
            chip = "Apple Silicon ARM64" if self.is_apple_silicon else f"Intel {self.arch}"
            return f"macOS ({chip})"
        if self.is_windows:
            return f"Windows ({self.arch})"
        return f"{self.system_raw} ({self.arch})"

    @property
    def ui_font_family(self) -> str:
        if self.is_macos:
            return "Helvetica Neue"
        return "Segoe UI"


def normalize_arch(machine: str) -> str:
    m = machine.strip().lower()
    if m in ("amd64", "x64", "x86_64"):
        return "x86_64"
    if m in ("arm64", "aarch64"):
        return "arm64"
    return m or "unknown"


def get_platform_info(
    *,
    system_override: str | None = None,
    machine_override: str | None = None,
    release_override: str | None = None,
) -> PlatformInfo:
    """Detect normalized OS and CPU architecture automatically."""
    sys_raw = system_override if system_override is not None else platform.system()
    sys_low = sys_raw.strip().lower()
    if sys_low.startswith("win"):
        os_name = "windows"
    elif sys_low == "darwin":
        os_name = "macos"
    else:
        os_name = sys_low or "unknown"

    arch = normalize_arch(
        machine_override if machine_override is not None else platform.machine()
    )
    rel = release_override if release_override is not None else platform.release()
    return PlatformInfo(os_name=os_name, system_raw=sys_raw, arch=arch, release=rel)


def default_app_data_dir(
    project_root: Path,
    *,
    platform_info: PlatformInfo | None = None,
    home_dir: Path | None = None,
) -> Path:
    """Return the appropriate platform-specific data directory."""
    info = platform_info or get_platform_info()
    home = home_dir or Path.home()
    if info.is_macos:
        return home / "Library" / "Application Support" / "FaceID-Vision"
    if info.is_windows:
        # Preserve local project data folder on Windows for existing installs
        return Path(project_root) / "data"
    xdg_data = os.getenv("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(xdg_data) / "FaceID-Vision"
    return home / ".local" / "share" / "FaceID-Vision"


def ui_font_family() -> str:
    """Return preferred UI font family for the current OS."""
    if sys.platform == "darwin":
        return "Helvetica Neue"
    return "Segoe UI"
