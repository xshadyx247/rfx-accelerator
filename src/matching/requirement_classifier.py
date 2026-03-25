"""Classify extracted requirements with Gemini."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.matching.gemini_client import generate_text
from src.utils.helpers import get_project_root


PROJECT_ROOT = get_project_root()
VALID_CATEGORIES = {"Functional", "Non-Functional", "Commercial", "Administrative"}
JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify extracted requirements with Gemini.")
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.json"),
        help="Path to extracted requirements JSON. Defaults to data/outputs/requirements.json.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements_classified.json"),
        help="Output path for classified requirements JSON.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on how many requirements to classify.",
    )
    parser.add_argument("--project-id", default=None, help="Optional GCP project id override for Gemini.")
    parser.add_argument("--location", default=None, help="Optional Vertex AI location override for Gemini.")
    parser.add_argument("--gemini-model", default=None, help="Optional Gemini model override.")
    return parser.parse_args()


def extract_json_object(text: str) -> Dict[str, Any]:
    match = JSON_PATTERN.search(text or "")
    if not match:
        raise ValueError("No JSON object found in Gemini response.")
    return json.loads(match.group(0))


def normalize_classification(payload: Dict[str, Any]) -> Dict[str, Any]:
    category = str(payload.get("category", "Unknown")).strip()
    if category not in VALID_CATEGORIES:
        category = "Unknown"

    complexity_value = payload.get("complexity", 3)
    try:
        complexity = int(complexity_value)
    except (TypeError, ValueError):
        complexity = 3

    complexity = min(5, max(1, complexity))
    return {"category": category, "complexity": complexity}


def classify_requirement(
    text: str,
    *,
    generator: Callable[..., str] = generate_text,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> Dict[str, Any]:
    prompt = f"""
Classify the following requirement into exactly one category:
Functional / Non-Functional / Commercial / Administrative.

Also assign a complexity score from 1 to 5, where 1 is very simple and 5 is highly complex.

Return valid JSON only:
{{"category": "...", "complexity": number}}

Requirement:
{text}
""".strip()

    response = generator(
        prompt,
        project_id=project_id,
        location=location,
        generation_model=generation_model,
    )

    try:
        return normalize_classification(extract_json_object(response))
    except Exception:
        return {"category": "Unknown", "complexity": 3}


def load_requirement_payload(input_path: Path) -> Dict[str, Any]:
    return json.loads(input_path.read_text(encoding="utf-8"))


def extract_requirements(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    requirements = payload.get("requirements")
    if isinstance(requirements, list):
        return [item for item in requirements if isinstance(item, dict)]

    blocks = payload.get("blocks")
    if isinstance(blocks, list):
        return [item for item in blocks if isinstance(item, dict) and item.get("is_requirement")]

    raise ValueError("Expected a requirements payload with a 'requirements' or 'blocks' list.")


def classify_requirements_payload(
    payload: Dict[str, Any],
    *,
    limit: Optional[int] = None,
    generator: Callable[..., str] = generate_text,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> Dict[str, Any]:
    requirements = extract_requirements(payload)
    if limit is not None:
        requirements = requirements[:limit]

    enriched_requirements: List[Dict[str, Any]] = []
    category_counts: Dict[str, int] = {}
    total_classification_seconds = 0.0

    for requirement in requirements:
        classification_start = time.perf_counter()
        classification = classify_requirement(
            requirement.get("text", ""),
            generator=generator,
            project_id=project_id,
            location=location,
            generation_model=generation_model,
        )
        classification_seconds = round(time.perf_counter() - classification_start, 4)
        total_classification_seconds += classification_seconds
        category = classification["category"]
        category_counts[category] = category_counts.get(category, 0) + 1
        enriched_requirements.append(
            {
                **requirement,
                "classification": classification,
                "timing": {
                    **requirement.get("timing", {}),
                    "classification_seconds": classification_seconds,
                },
            }
        )

    return {
        "source_requirement_count": len(extract_requirements(payload)),
        "classified_requirement_count": len(enriched_requirements),
        "categories": category_counts,
        "timing_summary": {
            "classification_total_seconds": round(total_classification_seconds, 4),
        },
        "requirements": enriched_requirements,
    }


def write_output(output_path: Path, payload: Dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    payload = load_requirement_payload(Path(args.input))
    classified_payload = classify_requirements_payload(
        payload,
        limit=args.limit,
        project_id=args.project_id,
        location=args.location,
        generation_model=args.gemini_model,
    )
    write_output(Path(args.output), classified_payload)
    print(
        json.dumps(
            {
                "output": args.output,
                "classified_requirement_count": classified_payload["classified_requirement_count"],
                "categories": classified_payload["categories"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
