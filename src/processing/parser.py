"""Run OCR on a PDF stored in Google Cloud Storage with Document AI."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from google.api_core.client_options import ClientOptions
from google.cloud import documentai, storage

from src.utils.helpers import get_project_root, parse_gcs_uri


PROJECT_ROOT = get_project_root()


def text_from_anchor(document_text: str, text_anchor: documentai.Document.TextAnchor) -> str:
    if not text_anchor.text_segments:
        return ""

    chunks: List[str] = []
    for segment in text_anchor.text_segments:
        start_index = int(segment.start_index) if segment.start_index else 0
        end_index = int(segment.end_index)
        chunks.append(document_text[start_index:end_index])
    return "".join(chunks)


def normalize_text(value: str) -> str:
    return " ".join(value.split())


def extract_blocks(document: documentai.Document) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    full_text = document.text or ""

    for page_index, page in enumerate(document.pages, start=1):
        for block_index, block in enumerate(page.blocks, start=1):
            block_text = normalize_text(text_from_anchor(full_text, block.layout.text_anchor))
            if not block_text:
                continue

            vertices = []
            if block.layout.bounding_poly and block.layout.bounding_poly.normalized_vertices:
                vertices = [
                    {"x": round(vertex.x, 4), "y": round(vertex.y, 4)}
                    for vertex in block.layout.bounding_poly.normalized_vertices
                ]

            blocks.append(
                {
                    "page": page_index,
                    "block_index": block_index,
                    "text": block_text,
                    "confidence": round(float(block.layout.confidence or 0.0), 4),
                    "bounding_poly": vertices,
                }
            )

    return blocks


def build_documentai_client(location: str) -> documentai.DocumentProcessorServiceClient:
    endpoint = f"{location}-documentai.googleapis.com"
    return documentai.DocumentProcessorServiceClient(
        client_options=ClientOptions(api_endpoint=endpoint),
    )


def process_pdf_from_gcs(
    gcs_uri: str,
    project_id: str,
    location: str,
    processor_id: str,
    imageless: bool = False,
) -> Dict[str, Any]:
    bucket_name, blob_name = parse_gcs_uri(gcs_uri)

    storage_client = storage.Client(project=project_id)
    blob = storage_client.bucket(bucket_name).blob(blob_name)
    pdf_bytes = blob.download_as_bytes()

    documentai_client = build_documentai_client(location)
    processor_name = documentai_client.processor_path(project_id, location, processor_id)

    request = {
        "name": processor_name,
        "raw_document": {
            "content": pdf_bytes,
            "mime_type": "application/pdf",
        },
        "process_options": {
            "ocr_config": {
                "enable_native_pdf_parsing": imageless,
            }
        },
    }
    result = documentai_client.process_document(request=request)

    document = result.document
    return {
        "source_gcs_uri": gcs_uri,
        "project_id": project_id,
        "location": location,
        "processor_id": processor_id,
        "ocr_mode": "imageless" if imageless else "standard",
        "page_count": len(document.pages),
        "text": document.text or "",
        "blocks": extract_blocks(document),
    }


def write_text_output(path: Path, blocks: List[Dict[str, Any]]) -> None:
    lines: List[str] = []
    for block in blocks:
        lines.append(f"[Page {block['page']} | Block {block['block_index']}]")
        lines.append(block["text"])
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a PDF from Cloud Storage, send it to Document AI OCR, and return text blocks."
    )
    parser.add_argument("--gcs-uri", required=True, help="Input PDF path like gs://bucket/file.pdf")
    parser.add_argument(
        "--project-id",
        default=os.getenv("GOOGLE_CLOUD_PROJECT"),
        help="GCP project id. Defaults to GOOGLE_CLOUD_PROJECT.",
    )
    parser.add_argument(
        "--location",
        default=os.getenv("DOCUMENTAI_LOCATION", "asia-south1"),
        help="Document AI processor region. Defaults to DOCUMENTAI_LOCATION or asia-south1.",
    )
    parser.add_argument(
        "--processor-id",
        default=os.getenv("DOCUMENTAI_PROCESSOR_ID"),
        help="Document AI processor id. Defaults to DOCUMENTAI_PROCESSOR_ID.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "parser_output.json"),
        help="JSON output path for OCR payload.",
    )
    parser.add_argument(
        "--text-output",
        help="Optional text output path with one OCR block per section.",
    )
    parser.add_argument(
        "--imageless",
        action="store_true",
        help="Enable imageless mode by setting enable_native_pdf_parsing=True.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.project_id:
        raise SystemExit("Missing --project-id and GOOGLE_CLOUD_PROJECT is not set.")
    if not args.processor_id:
        raise SystemExit("Missing --processor-id and DOCUMENTAI_PROCESSOR_ID is not set.")

    print(f"OCR mode: {'imageless' if args.imageless else 'standard'}")
    result = process_pdf_from_gcs(
        gcs_uri=args.gcs_uri,
        project_id=args.project_id,
        location=args.location,
        processor_id=args.processor_id,
        imageless=args.imageless,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.text_output:
        write_text_output(Path(args.text_output), result["blocks"])

    print(
        json.dumps(
            {
                "output": str(output_path),
                "page_count": result["page_count"],
                "block_count": len(result["blocks"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"rfx_parser failed: {exc}", file=sys.stderr)
        raise
