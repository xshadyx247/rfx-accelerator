"""Requirement-aware retrieval over the embedded capability library."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from google.api_core import exceptions as google_exceptions
from google.cloud import aiplatform

from src.matching.gemini_client import embed_text
from src.matching.vector_search import (
    keyword_overlap_score,
    normalize,
    normalize_semantic_score,
    search_capabilities_hybrid,
    tokenize,
)


def build_requirement_query(requirement: Dict[str, Any]) -> str:
    classification = requirement.get("classification", {})
    category = classification.get("category", "Unknown")
    complexity = classification.get("complexity", 3)
    heading = requirement.get("heading", "")
    keywords = ", ".join(requirement.get("keywords", []))
    text = requirement.get("text", "")

    parts = [f"Category: {category}", f"Complexity: {complexity}"]
    if heading:
        parts.append(f"Heading: {heading}")
    if keywords:
        parts.append(f"Keywords: {keywords}")
    parts.append(f"Requirement: {text}")
    return "\n".join(parts)


def build_requirement_keywords(requirement: Dict[str, Any]) -> List[str]:
    classification = requirement.get("classification", {})
    heading = requirement.get("heading", "")
    keywords = requirement.get("keywords", [])
    text = requirement.get("text", "")

    parts: List[str] = []
    if classification.get("category"):
        parts.append(str(classification["category"]))
    if heading:
        parts.append(str(heading))
    if isinstance(keywords, list) and keywords:
        parts.extend(str(keyword) for keyword in keywords)
    if text:
        parts.append(str(text))
    return parts


def build_retrieval_query(requirement: Dict[str, Any]) -> str:
    query_text = build_requirement_query(requirement)
    keyword_context = "\n".join(build_requirement_keywords(requirement))
    if not keyword_context:
        return query_text
    return f"{query_text}\nKeyword Focus:\n{keyword_context}"


def build_capability_lookup(capability_index: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        str(row["id"]): row
        for row in capability_index
        if isinstance(row, dict) and row.get("id")
    }


def vertex_search(
    query_embedding: List[float],
    *,
    project_id: str,
    location: str,
    endpoint_id: str,
    deployed_index_id: str,
    top_k: int = 3,
):
    aiplatform.init(project=project_id, location=location)
    endpoint_name = (
        endpoint_id
        if endpoint_id.startswith("projects/")
        else f"projects/{project_id}/locations/{location}/indexEndpoints/{endpoint_id}"
    )
    endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name=endpoint_name)
    resolved_deployed_index_id = resolve_deployed_index_id(endpoint, deployed_index_id)

    try:
        response = endpoint.find_neighbors(
            deployed_index_id=resolved_deployed_index_id,
            queries=[query_embedding],
            num_neighbors=top_k,
        )
        return response[0] if response else []
    except google_exceptions.MethodNotImplemented:
        response = endpoint.match(
            deployed_index_id=resolved_deployed_index_id,
            queries=[query_embedding],
            num_neighbors=top_k,
        )
        return response[0] if response else []


def resolve_deployed_index_id(endpoint: aiplatform.MatchingEngineIndexEndpoint, deployed_index_id: str) -> str:
    deployed_indexes = list(getattr(endpoint.gca_resource, "deployed_indexes", []))
    for deployed in deployed_indexes:
        actual_id = getattr(deployed, "id", "")
        display_name = getattr(deployed, "display_name", "")
        if deployed_index_id in {actual_id, display_name}:
            return actual_id
    return deployed_index_id


def map_vertex_neighbors_to_capabilities(
    neighbors,
    capability_lookup: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for neighbor in neighbors:
        capability_id = getattr(getattr(neighbor, "datapoint", None), "datapoint_id", "")
        if not capability_id:
            capability_id = getattr(neighbor, "id", "")
        if not capability_id:
            continue

        matched_capability = capability_lookup.get(capability_id, {})
        distance = getattr(neighbor, "distance", None)
        if distance is None:
            distance = getattr(neighbor, "score", 0.0)
        distance_value = round(float(distance), 6)
        results.append(
            {
                "id": capability_id,
                "topic": matched_capability.get("topic"),
                "text": matched_capability.get("text", ""),
                "semantic_score": distance_value,
                "keyword_score": None,
                "score": distance_value,
            }
        )
    return results


def apply_hybrid_keyword_fusion(
    query_text: str,
    candidates: List[Dict[str, Any]],
    *,
    top_k: int,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
) -> List[Dict[str, Any]]:
    query_terms = tokenize(query_text)
    total_weight = semantic_weight + keyword_weight
    if total_weight <= 0:
        semantic_weight = 0.7
        keyword_weight = 0.3
        total_weight = 1.0

    semantic_weight /= total_weight
    keyword_weight /= total_weight

    fused_results: List[Dict[str, Any]] = []
    for candidate in candidates:
        candidate_text = " ".join(
            part
            for part in [
                str(candidate.get("topic", "")),
                str(candidate.get("id", "")),
                str(candidate.get("text", "")),
            ]
            if part
        )
        raw_semantic_score = float(candidate.get("semantic_score", candidate.get("score", 0.0)) or 0.0)
        semantic_score = normalize_semantic_score(raw_semantic_score)
        keyword_score = keyword_overlap_score(query_terms, tokenize(candidate_text))
        hybrid_score = (semantic_weight * semantic_score) + (keyword_weight * keyword_score)
        fused_results.append(
            {
                **candidate,
                "semantic_score": round(raw_semantic_score, 6),
                "keyword_score": round(keyword_score, 6),
                "score": round(hybrid_score, 6),
            }
        )

    fused_results.sort(
        key=lambda item: (item["score"], item["keyword_score"], item["semantic_score"]),
        reverse=True,
    )
    return fused_results[: max(1, top_k)]


def assess_retrieval_coverage(
    retrieved_capabilities: List[Dict[str, Any]],
    *,
    threshold: float = 0.75,
) -> Dict[str, Any]:
    scores = [float(item.get("score", 0.0) or 0.0) for item in retrieved_capabilities]
    top_scores = sorted(scores, reverse=True)[:3]
    coverage_weights = [0.5, 0.3, 0.2]
    weighted_score = sum(weight * score for weight, score in zip(coverage_weights, top_scores))
    max_score = max(scores) if scores else 0.0
    score_gap = 0.0
    if len(top_scores) >= 2:
        score_gap = top_scores[0] - top_scores[1]
    elif len(top_scores) == 1:
        score_gap = top_scores[0]

    score_variance = 0.0
    if len(top_scores) > 1:
        mean_score = sum(top_scores) / len(top_scores)
        score_variance = sum((score - mean_score) ** 2 for score in top_scores) / len(top_scores)

    if weighted_score > 0.8 and score_gap > 0.1:
        confidence = "HIGH"
    elif weighted_score > 0.6:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    return {
        "max_score": round(max_score, 6),
        "weighted_score": round(weighted_score, 6),
        "top_scores": [round(score, 6) for score in top_scores],
        "score_gap": round(score_gap, 6),
        "score_variance": round(score_variance, 6),
        "threshold": threshold,
        "flag": "LOW_COVERAGE" if weighted_score < threshold else "OK",
        "confidence": confidence,
    }


def retrieve_capabilities_for_requirement(
    requirement: Dict[str, Any],
    capability_index: List[Dict[str, Any]],
    *,
    top_k: int = 3,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    embedding_model: Optional[str] = None,
    semantic_weight: float = 0.7,
    keyword_weight: float = 0.3,
    retrieval_backend: str = "local",
    vertex_endpoint_id: Optional[str] = None,
    vertex_deployed_index_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    query_text = build_retrieval_query(requirement)
    query_embedding = normalize(
        embed_text(
            query_text,
            project_id=project_id,
            location=location,
            embedding_model=embedding_model,
        )
    )

    if retrieval_backend == "vertex":
        if not project_id:
            raise ValueError("Vertex retrieval requires a project id.")
        if not location:
            raise ValueError("Vertex retrieval requires a location.")
        if not vertex_endpoint_id:
            raise ValueError("Vertex retrieval requires --vertex-endpoint-id.")
        if not vertex_deployed_index_id:
            raise ValueError("Vertex retrieval requires --vertex-deployed-index-id.")

        neighbors = vertex_search(
            query_embedding,
            project_id=project_id,
            location=location,
            endpoint_id=vertex_endpoint_id,
            deployed_index_id=vertex_deployed_index_id,
            top_k=max(top_k * 2, top_k),
        )
        capability_lookup = build_capability_lookup(capability_index)
        vertex_candidates = map_vertex_neighbors_to_capabilities(neighbors, capability_lookup)
        return apply_hybrid_keyword_fusion(
            query_text,
            vertex_candidates,
            top_k=top_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

    return search_capabilities_hybrid(
        query_text,
        query_embedding,
        capability_index,
        top_k=top_k,
        semantic_weight=semantic_weight,
        keyword_weight=keyword_weight,
    )
