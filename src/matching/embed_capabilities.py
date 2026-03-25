"""Build embeddings for reusable capability snippets."""

from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.matching.gemini_client import embed_text
from src.matching.vector_search import normalize
from src.utils.helpers import get_project_root


PROJECT_ROOT = get_project_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed capability text files into a JSONL index.")
    parser.add_argument(
        "--capability-dir",
        default=str(PROJECT_ROOT / "capabilities"),
        help="Folder containing capability .txt files.",
    )
    parser.add_argument(
        "--output",
        default=os.getenv(
            "RFX_CAPABILITY_INDEX",
            str(PROJECT_ROOT / "data" / "outputs" / "capabilities.jsonl"),
        ),
        help="Output JSONL path for the local retrieval index.",
    )
    parser.add_argument(
        "--vertex-output",
        default=os.getenv(
            "RFX_CAPABILITY_VERTEX_OUTPUT",
            str(PROJECT_ROOT / "data" / "outputs" / "capabilities.vertex.json"),
        ),
        help="Output JSONL path for Vertex Vector Search import.",
    )
    parser.add_argument("--project-id", default=None, help="Optional GCP project id override.")
    parser.add_argument("--location", default=None, help="Optional Vertex AI location override.")
    parser.add_argument("--embedding-model", default=None, help="Optional embedding model override.")
    return parser.parse_args()


def build_embeddings(
    capability_folder: str,
    output: str,
    *,
    vertex_output: Optional[str] = None,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> List[Dict[str, object]]:
    capability_path = Path(capability_folder)
    records: List[Dict[str, object]] = []

    txt_files = sorted(path for path in capability_path.glob("*.txt") if path.is_file())
    if not txt_files:
        raise ValueError(f"No .txt capability files found in {capability_path}")

    for path in txt_files:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        embedding = normalize(
            embed_text(
                text,
                project_id=project_id,
                location=location,
                embedding_model=embedding_model,
            )
        )
        records.append(
            {
                "id": path.name,
                "topic": path.stem,
                "text": text,
                "embedding": embedding,
                "normalized": True,
            }
        )

    write_jsonl(Path(output), records)

    if vertex_output:
        vertex_records = build_vertex_records(records)
        write_jsonl(Path(vertex_output), vertex_records)

    return records


def build_vertex_records(records: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    return [
        {
            "id": row["id"],
            "embedding": row["embedding"],
        }
        for row in records
    ]


def write_jsonl(output_path: Path, records: Iterable[Dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row) + "\n")


def main() -> int:
    args = parse_args()
    records = build_embeddings(
        args.capability_dir,
        args.output,
        vertex_output=args.vertex_output,
        project_id=args.project_id,
        location=args.location,
        embedding_model=args.embedding_model,
    )
    print(
        json.dumps(
            {
                "output": args.output,
                "vertex_output": args.vertex_output,
                "capability_count": len(records),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
