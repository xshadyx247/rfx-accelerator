"""Split large PDFs, upload chunks to GCS, OCR them with Document AI, and merge the results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Tuple

from src.ingestion.gcs_downloader import download_from_gcs
from src.processing.pdf_splitter import split_pdf
from src.processing.parser import process_pdf_from_gcs
from src.utils.helpers import get_project_root, get_source_pdf_name
from src.utils.logging_utils import append_error_log


ERROR_LOG_LOCK = Lock()
PROJECT_ROOT = get_project_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download a GCS PDF, split it into <=15-page chunks, upload each chunk to Cloud Storage, "
            "OCR each chunk with Document AI, and write one merged JSON output."
        )
    )
    parser.add_argument("--gcs-uri", required=True, help="GCS path to input PDF (gs://bucket/file.pdf)")
    parser.add_argument(
        "--project-id",
        default=os.getenv("GOOGLE_CLOUD_PROJECT"),
        help="GCP project id. Defaults to GOOGLE_CLOUD_PROJECT.",
    )
    parser.add_argument(
        "--location",
        default=os.getenv("DOCUMENTAI_LOCATION", "asia-south1"),
        help="Document AI region. Defaults to DOCUMENTAI_LOCATION or asia-south1.",
    )
    parser.add_argument(
        "--processor-id",
        default=os.getenv("DOCUMENTAI_PROCESSOR_ID"),
        help="Document AI processor id. Defaults to DOCUMENTAI_PROCESSOR_ID.",
    )
    parser.add_argument(
        "--bucket-name",
        default=os.getenv("RFX_RAW_DOCS_BUCKET", "rfx-raw-docs"),
        help="Cloud Storage bucket for uploaded chunk PDFs.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=15,
        help="Maximum pages per chunk. Defaults to 15, which is the safe limit for this pipeline.",
    )
    parser.add_argument(
        "--chunk-dir",
        default=str(PROJECT_ROOT / "data" / "intermediate" / "chunks"),
        help="Local directory for generated chunk PDFs. Defaults to data/intermediate/chunks.",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=os.getenv("RFX_CHUNK_PREFIX", "pipeline-chunks"),
        help="GCS object prefix for uploaded chunks. Defaults to RFX_CHUNK_PREFIX or pipeline-chunks.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "final_output.json"),
        help="Merged JSON output path. Defaults to data/outputs/final_output.json.",
    )
    parser.add_argument(
        "--requirements-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.json"),
        help="JSON output path for extracted requirements.",
    )
    parser.add_argument(
        "--requirements-markdown-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.md"),
        help="Markdown output path for extracted requirements.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Number of chunk-processing workers. Defaults to 3.",
    )
    parser.add_argument(
        "--errors-log",
        default=str(PROJECT_ROOT / "data" / "outputs" / "errors.log"),
        help="Append-only error log path. Defaults to data/outputs/errors.log.",
    )
    parser.add_argument(
        "--run-extractor",
        action="store_true",
        help="Run requirement_extractor.py on the merged output after OCR finishes.",
    )
    parser.add_argument(
        "--run-matching",
        action="store_true",
        help="Run Gemini classification, retrieval, and response generation after extraction.",
    )
    parser.add_argument(
        "--classification-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements_classified.json"),
        help="Output path for classified requirements JSON.",
    )
    parser.add_argument(
        "--capability-dir",
        default=str(PROJECT_ROOT / "capabilities"),
        help="Folder containing capability .txt files for retrieval.",
    )
    parser.add_argument(
        "--capability-index",
        default=str(PROJECT_ROOT / "data" / "outputs" / "capabilities.jsonl"),
        help="Path to the capability embedding JSONL index.",
    )
    parser.add_argument(
        "--matching-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirement_responses.json"),
        help="Output path for generated requirement responses JSON.",
    )
    parser.add_argument(
        "--matching-markdown-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirement_responses.md"),
        help="Markdown output path for generated requirement responses.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of capability matches to retrieve per requirement before reranking.",
    )
    parser.add_argument(
        "--final-top-k",
        type=int,
        default=3,
        help="Number of capability matches to keep after reranking.",
    )
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.75,
        help="Flag low coverage when the top retrieval score falls below this threshold.",
    )
    parser.add_argument(
        "--retrieval-backend",
        choices=["local", "vertex"],
        default="local",
        help="Use local hybrid retrieval or Vertex Vector Search during matching.",
    )
    parser.add_argument(
        "--vertex-endpoint-id",
        default=os.getenv("VERTEX_ENDPOINT_ID") or os.getenv("RFX_VERTEX_ENDPOINT_ID"),
        help="Vertex Vector Search endpoint id. Defaults to VERTEX_ENDPOINT_ID env var.",
    )
    parser.add_argument(
        "--vertex-deployed-index-id",
        default=os.getenv("VERTEX_DEPLOYED_INDEX_ID") or os.getenv("RFX_VERTEX_DEPLOYED_INDEX_ID"),
        help="Vertex deployed index id. Defaults to VERTEX_DEPLOYED_INDEX_ID env var.",
    )
    parser.add_argument(
        "--semantic-weight",
        type=float,
        default=0.7,
        help="Hybrid retrieval weight for embedding similarity.",
    )
    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=0.3,
        help="Hybrid retrieval weight for keyword overlap.",
    )
    parser.add_argument(
        "--requirement-limit",
        type=int,
        default=None,
        help="Optional limit on how many extracted requirements to send through Gemini.",
    )
    parser.add_argument(
        "--gemini-model",
        "--model",
        dest="gemini_model",
        default=os.getenv("RFX_GEMINI_MODEL", "gemini-2.5-flash"),
        help="Gemini model to use for classification and response generation.",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RFX_EMBEDDING_MODEL", "text-embedding-004"),
        help="Embedding model to use for capability indexing and retrieval.",
    )
    parser.add_argument(
        "--tone",
        default="Formal",
        help="Response tone: Formal, Technical, or Concise.",
    )
    parser.add_argument(
        "--rebuild-capability-index",
        action="store_true",
        help="Rebuild the capability index before retrieval even if a cached JSONL exists.",
    )
    parser.add_argument(
        "--imageless",
        action="store_true",
        help="Enable imageless OCR mode as a best-effort optimization. Chunking still stays capped at 15 pages.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete the local chunk directory after processing completes.",
    )
    return parser.parse_args()


def upload_to_gcs(local_file: str, bucket_name: str, project_id: str, blob_name: str) -> str:
    from google.cloud import storage

    client = storage.Client(project=project_id)
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(local_file)
    return f"gs://{bucket_name}/{blob_name}"


def renumber_blocks(blocks: List[Dict[str, Any]], page_offset: int) -> List[Dict[str, Any]]:
    adjusted_blocks: List[Dict[str, Any]] = []
    for block in blocks:
        adjusted_block = dict(block)
        page_value = adjusted_block.get("page")
        if isinstance(page_value, int):
            adjusted_block["page"] = page_value + page_offset
        adjusted_blocks.append(adjusted_block)
    return adjusted_blocks


def build_blob_name(gcs_prefix: str, input_pdf: Path, chunk_path: Path, chunk_index: int) -> str:
    unique_id = str(uuid.uuid4())[:8]
    prefix = gcs_prefix.strip("/ ")
    parts = [input_pdf.stem, f"{unique_id}_chunk_{chunk_index:03d}_{chunk_path.name}"]
    if prefix:
        parts.insert(0, prefix)
    return "/".join(parts)


def process_chunk(
    chunk_index: int,
    total_chunks: int,
    chunk_path: Path,
    original_pdf_name: Path,
    args: argparse.Namespace,
    error_log_path: Path,
) -> Tuple[int, Path, Dict[str, Any]]:
    print(f"Processing chunk {chunk_index}/{total_chunks} -> {chunk_path.name}")

    for attempt in range(3):
        try:
            blob_name = build_blob_name(args.gcs_prefix, original_pdf_name, chunk_path, chunk_index)
            gcs_uri = upload_to_gcs(
                local_file=str(chunk_path),
                bucket_name=args.bucket_name,
                project_id=args.project_id,
                blob_name=blob_name,
            )
            result = process_pdf_from_gcs(
                gcs_uri=gcs_uri,
                project_id=args.project_id,
                location=args.location,
                processor_id=args.processor_id,
                imageless=args.imageless,
            )
            return chunk_index, chunk_path, result
        except Exception as exc:
            print(f"Retry {attempt + 1}/3 failed: {exc}")
            append_error_log(
                error_log_path=error_log_path,
                source_gcs_uri=args.gcs_uri,
                chunk_name=chunk_path.name,
                exc=exc,
                lock=ERROR_LOG_LOCK,
            )
            time.sleep(2)

    raise RuntimeError(f"Failed after retries for chunk: {chunk_path.name}")


def main() -> int:
    start_time = time.time()
    args = parse_args()

    if not args.project_id:
        raise SystemExit("Missing --project-id and GOOGLE_CLOUD_PROJECT is not set.")
    if not args.processor_id:
        raise SystemExit("Missing --processor-id and DOCUMENTAI_PROCESSOR_ID is not set.")
    if args.max_workers <= 0:
        raise SystemExit("max_workers must be greater than 0.")
    safe_chunk_size = 15
    if args.chunk_size > safe_chunk_size:
        print(
            f"Requested chunk size {args.chunk_size} exceeds the safe processor limit. "
            f"Using {safe_chunk_size} pages per chunk."
        )
        args.chunk_size = safe_chunk_size

    temp_name = f"temp_{uuid.uuid4().hex[:8]}.pdf"
    input_pdf = PROJECT_ROOT / "data" / "raw" / temp_name
    source_pdf_name = get_source_pdf_name(args.gcs_uri)

    if args.imageless:
        print("OCR mode: imageless (best effort only; chunking remains capped at 15 pages)")
    else:
        print("OCR mode: standard")
    print(f"Downloading from GCS: {args.gcs_uri}")
    download_from_gcs(args.gcs_uri, str(input_pdf), args.project_id)

    if not input_pdf.exists():
        raise SystemExit(f"Download failed: {input_pdf}")

    try:
        chunk_paths = [Path(path) for path in split_pdf(str(input_pdf), args.chunk_dir, args.chunk_size)]
        error_log_path = Path(args.errors_log)

        all_results: List[Dict[str, Any]] = []
        combined_text_parts: List[str] = []
        combined_blocks: List[Dict[str, Any]] = []
        total_pages_processed = 0

        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            chunk_results = list(
                executor.map(
                    lambda item: process_chunk(
                        chunk_index=item[0],
                        total_chunks=len(chunk_paths),
                        chunk_path=item[1],
                        original_pdf_name=source_pdf_name,
                        args=args,
                        error_log_path=error_log_path,
                    ),
                    enumerate(chunk_paths, start=1),
                )
            )

        for chunk_index, chunk_path, result in sorted(chunk_results, key=lambda item: item[0]):
            adjusted_blocks = renumber_blocks(result.get("blocks", []), total_pages_processed)
            chunk_result = {
                **result,
                "chunk_index": chunk_index,
                "local_chunk_path": str(chunk_path),
                "global_page_start": total_pages_processed + 1,
                "global_page_end": total_pages_processed + result.get("page_count", 0),
                "blocks": adjusted_blocks,
            }

            all_results.append(chunk_result)
            if chunk_result.get("text"):
                combined_text_parts.append(chunk_result["text"])
            combined_blocks.extend(adjusted_blocks)
            total_pages_processed += result.get("page_count", 0)

        final_output = {
            "source_gcs_uri": args.gcs_uri,
            "source_file_name": source_pdf_name.name,
            "project_id": args.project_id,
            "location": args.location,
            "processor_id": args.processor_id,
            "ocr_mode": "imageless" if args.imageless else "standard",
            "bucket_name": args.bucket_name,
            "chunk_size": args.chunk_size,
            "chunk_count": len(all_results),
            "page_count": total_pages_processed,
            "text": "\n\n".join(combined_text_parts),
            "blocks": combined_blocks,
            "chunks": all_results,
        }

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(final_output, indent=2), encoding="utf-8")

        if args.run_extractor:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.extraction.requirement_extractor",
                    "--input",
                    str(output_path),
                    "--output",
                    args.requirements_output,
                    "--markdown-output",
                    args.requirements_markdown_output,
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )

        if args.run_matching:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.matching.pipeline",
                    "--requirements-input",
                    args.requirements_output,
                    "--classification-output",
                    args.classification_output,
                    "--capability-dir",
                    args.capability_dir,
                    "--capability-index",
                    args.capability_index,
                    "--output",
                    args.matching_output,
                    "--markdown-output",
                    args.matching_markdown_output,
                    "--top-k",
                    str(args.top_k),
                    "--final-top-k",
                    str(args.final_top_k),
                    "--coverage-threshold",
                    str(args.coverage_threshold),
                    "--retrieval-backend",
                    args.retrieval_backend,
                    "--semantic-weight",
                    str(args.semantic_weight),
                    "--keyword-weight",
                    str(args.keyword_weight),
                    "--project-id",
                    args.project_id,
                    "--location",
                    args.location,
                    "--gemini-model",
                    args.gemini_model,
                    "--tone",
                    args.tone,
                    "--embedding-model",
                    args.embedding_model,
                ]
                + (["--vertex-endpoint-id", args.vertex_endpoint_id] if args.vertex_endpoint_id else [])
                + (["--vertex-deployed-index-id", args.vertex_deployed_index_id] if args.vertex_deployed_index_id else [])
                + (["--limit", str(args.requirement_limit)] if args.requirement_limit else [])
                + (["--rebuild-capability-index"] if args.rebuild_capability_index else []),
                cwd=PROJECT_ROOT,
                check=True,
            )
    finally:
        if args.cleanup:
            shutil.rmtree(args.chunk_dir, ignore_errors=True)
        if input_pdf.exists():
            input_pdf.unlink()

    print(
        json.dumps(
            {
                "output": str(output_path),
                "requirements_output": args.requirements_output if args.run_extractor else None,
                "matching_output": args.matching_output if args.run_matching else None,
                "chunk_count": final_output["chunk_count"],
                "page_count": final_output["page_count"],
                "block_count": len(final_output["blocks"]),
            },
            indent=2,
        )
    )
    print(f"Processed {len(chunk_paths)} chunks across {total_pages_processed} pages")
    print(f"Total time: {round(time.time() - start_time, 2)} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
