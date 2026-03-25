"""Append-only logging helpers for pipeline diagnostics."""

from __future__ import annotations

from pathlib import Path
from threading import Lock


def append_error_log(
    error_log_path: Path,
    source_gcs_uri: str,
    chunk_name: str,
    exc: Exception,
    lock: Lock | None = None,
) -> None:
    error_log_path.parent.mkdir(parents=True, exist_ok=True)
    message = f"[{source_gcs_uri}] chunk={chunk_name}: {exc}\n"

    if lock is None:
        with error_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(message)
        return

    with lock:
        with error_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(message)

