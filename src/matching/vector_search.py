"""Local vector search helpers for capability retrieval."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def load_capability_index(index_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(index_path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize(vector: Iterable[float]) -> List[float]:
    values = list(vector)
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return values
    return [value / norm for value in values]


def dot_product(left: Iterable[float], right: Iterable[float]) -> float:
    left_values = list(left)
    right_values = list(right)
    if len(left_values) != len(right_values) or not left_values:
        return 0.0
    return sum(l * r for l, r in zip(left_values, right_values))


def tokenize(text: str) -> List[str]:
    return [token for token in TOKEN_PATTERN.findall(text.lower()) if len(token) > 1 and token not in STOPWORDS]


def keyword_overlap_score(query_terms: Sequence[str], candidate_terms: Sequence[str]) -> float:
    query_set = set(query_terms)
    candidate_set = set(candidate_terms)
    if not query_set or not candidate_set:
        return 0.0

    overlap = query_set & candidate_set
    if not overlap:
        return 0.0

    precision = len(overlap) / len(candidate_set)
    recall = len(overlap) / len(query_set)
    if precision + recall == 0:
        return 0.0

    return (2 * precision * recall) / (precision + recall)


def normalize_semantic_score(score: float) -> float:
    return max(0.0, min(1.0, (score + 1.0) / 2.0))


def search_capabilities(
    query_embedding: List[float],
    capability_index: List[Dict[str, Any]],
    *,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    query_norm = normalize(query_embedding)
    scored_results: List[Dict[str, Any]] = []

    for row in capability_index:
        candidate_embedding = row.get("embedding", [])
        if not row.get("normalized", False):
            candidate_embedding = normalize(candidate_embedding)
        score = dot_product(query_norm, candidate_embedding)
        scored_results.append(
            {
                "id": row.get("id"),
                "topic": row.get("topic"),
                "text": row.get("text"),
                "score": round(score, 6),
            }
        )

    scored_results.sort(key=lambda item: item["score"], reverse=True)
    return scored_results[: max(1, top_k)]


def search_capabilities_hybrid(
    query_text: str,
    query_embedding: List[float],
    capability_index: List[Dict[str, Any]],
    *,
    top_k: int = 3,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> List[Dict[str, Any]]:
    query_terms = tokenize(query_text)
    query_norm = normalize(query_embedding)
    scored_results: List[Dict[str, Any]] = []

    total_weight = semantic_weight + keyword_weight
    if total_weight <= 0:
        semantic_weight = 0.7
        keyword_weight = 0.3
        total_weight = 1.0

    semantic_weight /= total_weight
    keyword_weight /= total_weight

    for row in capability_index:
        candidate_embedding = row.get("embedding", [])
        if not row.get("normalized", False):
            candidate_embedding = normalize(candidate_embedding)
        raw_semantic_score = dot_product(query_norm, candidate_embedding)
        semantic_score = normalize_semantic_score(raw_semantic_score)
        candidate_text = " ".join(
            part for part in [str(row.get("topic", "")), str(row.get("id", "")), str(row.get("text", ""))] if part
        )
        keyword_score = keyword_overlap_score(query_terms, tokenize(candidate_text))
        hybrid_score = (semantic_weight * semantic_score) + (keyword_weight * keyword_score)

        scored_results.append(
            {
                "id": row.get("id"),
                "topic": row.get("topic"),
                "text": row.get("text"),
                "semantic_score": round(raw_semantic_score, 6),
                "keyword_score": round(keyword_score, 6),
                "score": round(hybrid_score, 6),
            }
        )

    scored_results.sort(
        key=lambda item: (item["score"], item["keyword_score"], item["semantic_score"]),
        reverse=True,
    )
    return scored_results[: max(1, top_k)]
