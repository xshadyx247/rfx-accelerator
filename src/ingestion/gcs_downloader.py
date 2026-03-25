"""Google Cloud Storage download helpers."""

from __future__ import annotations

from pathlib import Path

from google.cloud import storage

from src.utils.helpers import parse_gcs_uri


def download_from_gcs(gcs_uri: str, local_path: str, project_id: str) -> None:
    bucket_name, blob_name = parse_gcs_uri(gcs_uri)

    target_path = Path(local_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    client = storage.Client(project=project_id)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.download_to_filename(str(target_path))
