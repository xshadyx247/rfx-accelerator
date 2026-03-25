"""End-to-end requirement understanding, retrieval, and Gemini response generation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.matching.embed_capabilities import build_embeddings
from src.matching.requirement_classifier import classify_requirements_payload, extract_requirements
from src.matching.response_generator import generate_requirement_response, rerank_capabilities, write_markdown_summary
from src.matching.retrieval import assess_retrieval_coverage, retrieve_capabilities_for_requirement
from src.matching.vector_search import load_capability_index
from src.utils.helpers import get_project_root


PROJECT_ROOT = get_project_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run requirement classification, capability retrieval, and Gemini response generation."
    )
    parser.add_argument(
        "--requirements-input",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.json"),
        help="Path to extracted requirements JSON.",
    )
    parser.add_argument(
        "--classification-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements_classified.json"),
        help="Where to write the classified requirements JSON.",
    )
    parser.add_argument(
        "--capability-dir",
        default=str(PROJECT_ROOT / "capabilities"),
        help="Folder containing capability .txt files.",
    )
    parser.add_argument(
        "--capability-index",
        default=str(PROJECT_ROOT / "data" / "outputs" / "capabilities.jsonl"),
        help="Path to the capability embedding JSONL index.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirement_responses.json"),
        help="Final JSON output path.",
    )
    parser.add_argument(
        "--markdown-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirement_responses.md"),
        help="Final Markdown output path.",
    )
    parser.add_argument("--project-id", default=None, help="Optional GCP project id override.")
    parser.add_argument("--location", default=None, help="Optional Vertex AI location override.")
    parser.add_argument("--gemini-model", "--model", dest="gemini_model", default=None, help="Optional Gemini model override.")
    parser.add_argument("--embedding-model", default=None, help="Optional embedding model override.")
    parser.add_argument("--tone", default="Formal", help="Response tone: Formal, Technical, or Concise.")
    parser.add_argument(
        "--retrieval-backend",
        choices=["local", "vertex"],
        default="local",
        help="Choose local hybrid retrieval or Vertex Vector Search.",
    )
    parser.add_argument("--vertex-endpoint-id", default=None, help="Vertex Vector Search endpoint id.")
    parser.add_argument("--vertex-deployed-index-id", default=None, help="Vertex deployed index id.")
    parser.add_argument("--top-k", type=int, default=5, help="How many capability matches to retrieve before reranking.")
    parser.add_argument("--final-top-k", type=int, default=3, help="How many capability matches to keep after reranking.")
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.75,
        help="Flag low coverage when the best retrieval score falls below this threshold.",
    )
    parser.add_argument("--semantic-weight", type=float, default=0.7, help="Hybrid retrieval weight for embeddings.")
    parser.add_argument("--keyword-weight", type=float, default=0.3, help="Hybrid retrieval weight for keyword overlap.")
    parser.add_argument("--limit", type=int, default=None, help="Optional requirement processing limit.")
    parser.add_argument(
        "--rebuild-capability-index",
        action="store_true",
        help="Rebuild the capability embedding index even if it already exists.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_matching_pipeline(
    requirements_input: str,
    capability_dir: str,
    capability_index: str,
    output: str,
    markdown_output: str,
    *,
    classification_output: Optional[str] = None,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    gemini_model: Optional[str] = None,
    embedding_model: Optional[str] = None,
    tone: str = "Formal",
    retrieval_backend: str = "local",
    vertex_endpoint_id: Optional[str] = None,
    vertex_deployed_index_id: Optional[str] = None,
    top_k: int = 5,
    final_top_k: int = 3,
    coverage_threshold: float = 0.75,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
    limit: Optional[int] = None,
    rebuild_capability_index: bool = False,
) -> Dict[str, Any]:
    requirements_payload = load_json(Path(requirements_input))
    planned_requirement_count = len(extract_requirements(requirements_payload))
    if limit is not None:
        planned_requirement_count = min(planned_requirement_count, limit)

    print(f"[matching] Classification started for {planned_requirement_count} requirements.", flush=True)

    classified_payload = classify_requirements_payload(
        requirements_payload,
        limit=limit,
        project_id=project_id,
        location=location,
        generation_model=gemini_model,
    )
    print("[matching] Classification complete.", flush=True)
    if classification_output:
        write_json(Path(classification_output), classified_payload)

    capability_index_path = Path(capability_index)
    if rebuild_capability_index or not capability_index_path.exists():
        build_embeddings(
            capability_dir,
            str(capability_index_path),
            project_id=project_id,
            location=location,
            embedding_model=embedding_model,
        )

    embedded_capabilities = load_capability_index(capability_index_path)

    results: List[Dict[str, Any]] = []
    classification_total_seconds = float(
        classified_payload.get("timing_summary", {}).get("classification_total_seconds", 0.0)
    )
    retrieval_total_seconds = 0.0
    rerank_total_seconds = 0.0
    generation_total_seconds = 0.0
    requirement_total_seconds = 0.0

    total_requirements = len(classified_payload["requirements"])
    for index, requirement in enumerate(classified_payload["requirements"], start=1):
        requirement_start = time.perf_counter()

        print(f"[matching] Requirement {index}/{total_requirements}: retrieval.", flush=True)
        retrieval_start = time.perf_counter()
        retrieved_candidates = retrieve_capabilities_for_requirement(
            requirement,
            embedded_capabilities,
            top_k=top_k,
            project_id=project_id,
            location=location,
            embedding_model=embedding_model,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            retrieval_backend=retrieval_backend,
            vertex_endpoint_id=vertex_endpoint_id,
            vertex_deployed_index_id=vertex_deployed_index_id,
        )
        retrieval_seconds = round(time.perf_counter() - retrieval_start, 4)
        retrieval_total_seconds += retrieval_seconds

        coverage = assess_retrieval_coverage(retrieved_candidates, threshold=coverage_threshold)

        print(f"[matching] Requirement {index}/{total_requirements}: rerank.", flush=True)
        rerank_start = time.perf_counter()
        reranked = rerank_capabilities(
            requirement,
            retrieved_candidates,
            final_top_k=final_top_k,
            project_id=project_id,
            location=location,
            generation_model=gemini_model,
        )
        rerank_seconds = round(time.perf_counter() - rerank_start, 4)
        rerank_total_seconds += rerank_seconds

        retrieved_capabilities = reranked["selected_capabilities"]

        print(f"[matching] Requirement {index}/{total_requirements}: generation.", flush=True)
        generation_start = time.perf_counter()
        generated_response = generate_requirement_response(
            requirement,
            retrieved_capabilities,
            coverage=coverage,
            tone=tone,
            project_id=project_id,
            location=location,
            generation_model=gemini_model,
        )
        generation_seconds = round(time.perf_counter() - generation_start, 4)
        generation_total_seconds += generation_seconds

        requirement_seconds = round(time.perf_counter() - requirement_start, 4)
        requirement_total_seconds += requirement_seconds
        print(f"[matching] Requirement {index}/{total_requirements}: complete.", flush=True)
        existing_timing = requirement.get("timing", {})
        timing = {
            **existing_timing,
            "retrieval_seconds": retrieval_seconds,
            "rerank_seconds": rerank_seconds,
            "generation_seconds": generation_seconds,
            "total_seconds": round(
                float(existing_timing.get("classification_seconds", 0.0))
                + retrieval_seconds
                + rerank_seconds
                + generation_seconds,
                4,
            ),
            "matching_loop_seconds": requirement_seconds,
        }

        results.append(
            {
                **requirement,
                "retrieval_candidates": retrieved_candidates,
                "retrieved_capabilities": retrieved_capabilities,
                "reranking": {
                    "selected_ids": reranked["selected_ids"],
                    "reasoning": reranked["reasoning"],
                },
                "coverage": coverage,
                "generated_response": generated_response,
                "timing": timing,
            }
        )

    final_payload = {
        "source_requirements_file": requirements_input,
        "capability_index": str(capability_index_path),
        "source_requirement_count": len(extract_requirements(requirements_payload)),
        "requirement_count": len(results),
        "top_k": top_k,
        "final_top_k": final_top_k,
        "coverage_threshold": coverage_threshold,
        "retrieval_mode": "vertex" if retrieval_backend == "vertex" else "hybrid",
        "retrieval_weights": {
            "semantic_weight": semantic_weight,
            "keyword_weight": keyword_weight,
        },
        "generation": {
            "model": gemini_model,
            "tone": tone,
        },
        "timing_summary": {
            "classification_total_seconds": round(classification_total_seconds, 4),
            "retrieval_total_seconds": round(retrieval_total_seconds, 4),
            "rerank_total_seconds": round(rerank_total_seconds, 4),
            "generation_total_seconds": round(generation_total_seconds, 4),
            "matching_total_seconds": round(requirement_total_seconds, 4),
            "end_to_end_total_seconds": round(
                classification_total_seconds
                + retrieval_total_seconds
                + rerank_total_seconds
                + generation_total_seconds,
                4,
            ),
        },
        "vertex": {
            "endpoint_id": vertex_endpoint_id,
            "deployed_index_id": vertex_deployed_index_id,
        }
        if retrieval_backend == "vertex"
        else None,
        "results": results,
    }

    write_json(Path(output), final_payload)
    write_markdown_summary(markdown_output, final_payload)
    return final_payload


def main() -> int:
    args = parse_args()
    payload = run_matching_pipeline(
        requirements_input=args.requirements_input,
        capability_dir=args.capability_dir,
        capability_index=args.capability_index,
        output=args.output,
        markdown_output=args.markdown_output,
        classification_output=args.classification_output,
        project_id=args.project_id,
        location=args.location,
        gemini_model=args.gemini_model,
        embedding_model=args.embedding_model,
        tone=args.tone,
        retrieval_backend=args.retrieval_backend,
        vertex_endpoint_id=args.vertex_endpoint_id,
        vertex_deployed_index_id=args.vertex_deployed_index_id,
        top_k=args.top_k,
        final_top_k=args.final_top_k,
        coverage_threshold=args.coverage_threshold,
        semantic_weight=args.semantic_weight,
        keyword_weight=args.keyword_weight,
        limit=args.limit,
        rebuild_capability_index=args.rebuild_capability_index,
    )
    print(
        json.dumps(
            {
                "output": args.output,
                "markdown_output": args.markdown_output,
                "requirement_count": payload["requirement_count"],
                "capability_index": args.capability_index,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
