"""Dedicated background synchronization worker for Supabase auth and encrypted sync."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from PySide6.QtCore import QThread, Signal

from faceid_vision.cloud.sync_engine import SyncEngine, SyncReport


class SyncWorker(QThread):
    """Executes manual and automatic Supabase sync tasks off the UI thread."""

    sync_started = Signal()
    sync_finished = Signal(object)  # SyncReport
    action_completed = Signal(str, bool, str)  # (action_name, ok, message)

    def __init__(
        self,
        sync_engine: SyncEngine | None,
        auto_sync_enabled: bool = True,
        interval_seconds: int = 60,
    ) -> None:
        super().__init__()
        self.sync_engine = sync_engine
        self.auto_sync_enabled = auto_sync_enabled
        self.interval_seconds = max(15, interval_seconds)
        self._tasks: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._stop_event = threading.Event()

    def update_auto_sync(self, enabled: bool, interval_seconds: int | None = None) -> None:
        self.auto_sync_enabled = enabled
        if interval_seconds is not None:
            self.interval_seconds = max(15, interval_seconds)

    def request_sync(self) -> None:
        self._tasks.put(("sync", {}))

    def request_provision_key(self, passphrase: str) -> None:
        self._tasks.put(("provision_key", {"passphrase": passphrase}))

    def request_restore_key(self, passphrase: str) -> None:
        self._tasks.put(("restore_key", {"passphrase": passphrase}))

    def stop(self) -> None:
        self._stop_event.set()
        self._tasks.put(("stop", {}))
        self.wait(3000)

    def run(self) -> None:
        self._stop_event.clear()
        last_auto = time.monotonic()

        while not self._stop_event.is_set():
            try:
                task, payload = self._tasks.get(timeout=1.0)
            except queue.Empty:
                if (
                    self.auto_sync_enabled
                    and self.sync_engine is not None
                    and self.sync_engine.gateway.is_authenticated()
                    and (time.monotonic() - last_auto) >= self.interval_seconds
                ):
                    last_auto = time.monotonic()
                    self._run_sync()
                continue

            if task == "stop":
                break
            if task == "sync":
                last_auto = time.monotonic()
                self._run_sync()
            elif task == "provision_key":
                self._run_provision_key(payload["passphrase"])
            elif task == "restore_key":
                self._run_restore_key(payload["passphrase"])

    def _run_sync(self) -> None:
        if self.sync_engine is None:
            self.sync_finished.emit(
                SyncReport(ok=False, message="Supabase is not configured (.env missing).")
            )
            return
        self.sync_started.emit()
        try:
            report = self.sync_engine.sync_now()
            self.sync_finished.emit(report)
        except Exception as exc:
            self.sync_finished.emit(SyncReport(ok=False, message=str(exc)))

    def _run_provision_key(self, passphrase: str) -> None:
        if self.sync_engine is None:
            self.action_completed.emit("provision_key", False, "Supabase not configured.")
            return
        try:
            key_id = self.sync_engine.provision_recovery_key(passphrase)
            self.action_completed.emit(
                "provision_key",
                True,
                f"Recovery key vault provisioned ({key_id}).",
            )
        except Exception as exc:
            self.action_completed.emit("provision_key", False, str(exc))

    def _run_restore_key(self, passphrase: str) -> None:
        if self.sync_engine is None:
            self.action_completed.emit("restore_key", False, "Supabase not configured.")
            return
        try:
            key_id = self.sync_engine.restore_recovery_key(passphrase)
            self.action_completed.emit(
                "restore_key",
                True,
                f"Restored encryption key ({key_id}) onto this device.",
            )
        except Exception as exc:
            self.action_completed.emit("restore_key", False, str(exc))
