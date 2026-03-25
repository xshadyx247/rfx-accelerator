"""Shared helper functions for path and GCS handling."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_gcs_uri(gcs_uri: str) -> Tuple[str, str]:
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Invalid GCS URI: {gcs_uri}")

    path_without_scheme = gcs_uri[5:]
    if "/" not in path_without_scheme:
        raise ValueError(f"GCS URI must include an object path, got: {gcs_uri}")

    bucket_name, blob_name = path_without_scheme.split("/", 1)
    return bucket_name, blob_name


def get_source_pdf_name(gcs_uri: str) -> Path:
    _, blob_name = parse_gcs_uri(gcs_uri)
    return Path(Path(blob_name).name)
