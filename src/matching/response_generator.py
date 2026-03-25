"""Generate proposal-ready requirement responses from retrieved capabilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.matching.gemini_client import generate_text
from src.matching.requirement_classifier import extract_json_object


def tone_instruction_for_prompt(tone: str) -> str:
    tone_map = {
        "Formal": "Write in a formal, professional pre-sales tone.",
        "Technical": "Write in a detailed, technical tone with concrete specifics.",
        "Concise": "Write in a concise, direct, executive-friendly tone.",
    }
    return tone_map.get(tone, tone_map["Formal"])


def requirement_response_guidance(category: str) -> str:
    if category == "Functional":
        return "Focus on product capabilities, workflows, integrations, and user-facing functionality."
    if category == "Non-Functional":
        return "Focus on performance, security, availability, scalability, controls, and service levels."
    if category == "Commercial":
        return "Focus on pricing structure, licensing, support packaging, commercial flexibility, and contractual clarity."
    if category == "Administrative":
        return "Focus on governance, compliance process, documentation, communication flow, and delivery administration."
    return "Focus on the most direct capability evidence and keep the answer formal and specific."


def build_capability_context(retrieved_capabilities: List[Dict[str, Any]]) -> str:
    return "\n\n".join(
        [
            (
                f"Capability: {item['id']}\n"
                f"Hybrid Score: {item['score']}\n"
                f"Semantic Score: {item.get('semantic_score', '')}\n"
                f"Keyword Score: {item.get('keyword_score', '')}\n"
                f"Text: {item['text']}"
            )
            for item in retrieved_capabilities
        ]
    )


def build_rerank_prompt(
    requirement: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    *,
    final_top_k: int,
) -> str:
    classification = requirement.get("classification", {})
    capability_context = build_capability_context(retrieved_capabilities)

    return f"""
You are reranking retrieved capabilities for a {classification.get("category", "Unknown")} requirement.

Pick the {final_top_k} best capability ids for drafting the final response.
Prefer direct requirement coverage over generic similarity.

Return valid JSON only:
{{
  "selected_ids": ["capability ids in best-first order"],
  "reasoning": "short reranking summary"
}}

Requirement heading: {requirement.get("heading", "")}
Requirement text:
{requirement.get("text", "")}

Candidate capabilities:
{capability_context}
""".strip()


def normalize_rerank_payload(
    payload: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    *,
    final_top_k: int,
) -> Dict[str, Any]:
    selected_ids = payload.get("selected_ids", [])
    if not isinstance(selected_ids, list):
        selected_ids = []

    selected_lookup = {item["id"]: item for item in retrieved_capabilities if item.get("id")}
    selected_capabilities = [selected_lookup[item_id] for item_id in selected_ids if item_id in selected_lookup]

    if not selected_capabilities:
        selected_capabilities = retrieved_capabilities[:final_top_k]

    return {
        "selected_ids": [item["id"] for item in selected_capabilities[:final_top_k]],
        "selected_capabilities": selected_capabilities[:final_top_k],
        "reasoning": str(payload.get("reasoning", "")).strip(),
    }


def rerank_capabilities(
    requirement: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    *,
    final_top_k: int = 3,
    generator: Callable[..., str] = generate_text,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> Dict[str, Any]:
    if len(retrieved_capabilities) <= final_top_k:
        return {
            "selected_ids": [item["id"] for item in retrieved_capabilities if item.get("id")],
            "selected_capabilities": retrieved_capabilities[:final_top_k],
            "reasoning": "Candidate set already within final selection limit.",
        }

    rerank_prompt = build_rerank_prompt(requirement, retrieved_capabilities, final_top_k=final_top_k)
    rerank_response = generator(
        rerank_prompt,
        project_id=project_id,
        location=location,
        generation_model=generation_model,
    )

    try:
        return normalize_rerank_payload(
            extract_json_object(rerank_response),
            retrieved_capabilities,
            final_top_k=final_top_k,
        )
    except Exception:
        return {
            "selected_ids": [item["id"] for item in retrieved_capabilities[:final_top_k] if item.get("id")],
            "selected_capabilities": retrieved_capabilities[:final_top_k],
            "reasoning": "Fallback to score-ordered retrieval because reranking response was invalid.",
        }


def build_analysis_prompt(
    requirement: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    coverage: Dict[str, Any],
    *,
    tone: str,
) -> str:
    classification = requirement.get("classification", {})
    category = classification.get("category", "Unknown")
    capability_context = build_capability_context(retrieved_capabilities)

    return f"""
You are reviewing retrieved evidence before drafting an RFX response to a {category} requirement.

Use only the capability context below.
Do not invent evidence.
If coverage is LOW_COVERAGE, be conservative and do not return a High fit.
Guidance: {requirement_response_guidance(category)}
Tone: {tone_instruction_for_prompt(tone)}

Return valid JSON only:
{{
  "fit": "High|Medium|Low",
  "matched_capabilities": ["capability ids"],
  "strengths": ["specific supported points"],
  "gaps": ["specific unsupported or weakly supported points"],
  "grounding_summary": "1-2 sentence evidence summary"
}}

Requirement category: {classification.get("category", "Unknown")}
Requirement complexity: {classification.get("complexity", 3)}
Coverage flag: {coverage.get("flag", "OK")}
Top retrieval score: {coverage.get("max_score", 0.0)}
Requirement heading: {requirement.get("heading", "")}
Requirement text:
{requirement.get("text", "")}

Capability context:
{capability_context}
""".strip()


def normalize_analysis_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    fit = str(payload.get("fit", "Medium")).strip().title()
    if fit not in {"High", "Medium", "Low"}:
        fit = "Medium"

    matched_capabilities = payload.get("matched_capabilities", [])
    if not isinstance(matched_capabilities, list):
        matched_capabilities = []

    strengths = payload.get("strengths", [])
    if not isinstance(strengths, list):
        strengths = []

    gaps = payload.get("gaps", [])
    if not isinstance(gaps, list):
        gaps = []

    return {
        "fit": fit,
        "matched_capabilities": [str(item).strip() for item in matched_capabilities if str(item).strip()],
        "strengths": [str(item).strip() for item in strengths if str(item).strip()],
        "gaps": [str(item).strip() for item in gaps if str(item).strip()],
        "grounding_summary": str(payload.get("grounding_summary", "")).strip(),
    }


def fallback_analysis(
    requirement: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    coverage: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "fit": "Low" if coverage.get("flag") == "LOW_COVERAGE" else ("Medium" if retrieved_capabilities else "Low"),
        "matched_capabilities": [item["id"] for item in retrieved_capabilities[:2] if item.get("id")],
        "strengths": [f"Retrieved {len(retrieved_capabilities)} potentially relevant capability snippets."],
        "gaps": (
            [f"Top retrieval score {coverage.get('max_score', 0.0)} is below threshold {coverage.get('threshold', 0.75)}."]
            if coverage.get("flag") == "LOW_COVERAGE"
            else []
        ),
        "grounding_summary": f"Top matches were drawn from {', '.join(item['id'] for item in retrieved_capabilities[:2])}.",
    }


def build_synthesis_prompt(
    requirement: Dict[str, Any],
    analysis: Dict[str, Any],
    coverage: Dict[str, Any],
    *,
    tone: str,
) -> str:
    classification = requirement.get("classification", {})
    category = classification.get("category", "Unknown")
    return f"""
You are drafting the final RFX proposal response to a {category} requirement from grounded analysis.

Rules:
- Use the analysis only.
- Write one formal, professional paragraph of about 90 to 150 words.
- Do not invent details not stated in the analysis.
- If there are gaps, acknowledge them carefully without overstating capability.
- If coverage is LOW_COVERAGE, explicitly avoid overconfident wording.
- Avoid chatty phrasing, filler, and generic AI language.
- {requirement_response_guidance(category)}
- {tone_instruction_for_prompt(tone)}

Return valid JSON only:
{{
  "response": "formal proposal paragraph",
  "key_capabilities": ["capability ids or short capability labels"],
  "fit": "High|Medium|Low",
  "gap": "short gap statement or empty string"
}}

Requirement text:
{requirement.get("text", "")}

Coverage:
{coverage}

Analysis:
{analysis}
""".strip()


def normalize_generation_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    fit = str(payload.get("fit", "Medium")).strip().title()
    if fit not in {"High", "Medium", "Low"}:
        fit = "Medium"

    response = str(payload.get("response", "")).strip()
    gap = str(payload.get("gap", "")).strip()
    key_capabilities = payload.get("key_capabilities", [])
    if not isinstance(key_capabilities, list):
        key_capabilities = []

    return {
        "response": response,
        "key_capabilities": [str(item).strip() for item in key_capabilities if str(item).strip()],
        "fit": fit,
        "gap": gap,
    }


def generate_requirement_response(
    requirement: Dict[str, Any],
    retrieved_capabilities: List[Dict[str, Any]],
    *,
    coverage: Optional[Dict[str, Any]] = None,
    tone: str = "Formal",
    generator: Callable[..., str] = generate_text,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> Dict[str, Any]:
    coverage = coverage or {"flag": "OK", "max_score": 1.0, "threshold": 0.75}
    analysis_prompt = build_analysis_prompt(requirement, retrieved_capabilities, coverage, tone=tone)
    analysis_response = generator(
        analysis_prompt,
        project_id=project_id,
        location=location,
        generation_model=generation_model,
    )

    try:
        analysis = normalize_analysis_payload(extract_json_object(analysis_response))
    except Exception:
        analysis = fallback_analysis(requirement, retrieved_capabilities, coverage)

    synthesis_prompt = build_synthesis_prompt(requirement, analysis, coverage, tone=tone)
    synthesis_response = generator(
        synthesis_prompt,
        project_id=project_id,
        location=location,
        generation_model=generation_model,
    )

    try:
        generated = normalize_generation_payload(extract_json_object(synthesis_response))
    except Exception:
        generated = {
            "response": synthesis_response.strip(),
            "key_capabilities": analysis.get("matched_capabilities", [])[:3],
            "fit": analysis["fit"],
            "gap": "",
        }

    if coverage.get("flag") == "LOW_COVERAGE" and generated["fit"] == "High":
        generated["fit"] = "Medium"
    if coverage.get("confidence") == "LOW" and generated["fit"] == "High":
        generated["fit"] = "Medium"

    return {**generated, "analysis": analysis, "coverage": coverage}


def write_markdown_summary(output_path: str, payload: Dict[str, Any]) -> None:
    lines = [
        "# Requirement Responses",
        "",
        f"- Requirements processed: {payload['requirement_count']}",
        f"- Capability index: {payload['capability_index']}",
        f"- Retrieval mode: {payload.get('retrieval_mode', 'semantic')}",
        "",
    ]

    for item in payload["results"]:
        analysis = item["generated_response"].get("analysis", {})
        coverage = item.get("coverage", {})
        lines.extend(
            [
                f"## {item['block_id']}",
                "",
                f"Category: {item['classification']['category']}",
                f"Complexity: {item['classification']['complexity']}",
                f"Fit: {item['generated_response']['fit']}",
                (
                f"Coverage: {coverage.get('flag', 'OK')} "
                f"(weighted: {coverage.get('weighted_score', 0.0)}, "
                f"max: {coverage.get('max_score', 0.0)}, "
                f"gap: {coverage.get('score_gap', 0.0)}, "
                f"confidence: {coverage.get('confidence', 'LOW')})"
                ),
                "",
                "Requirement:",
                item["text"],
                "",
                "Candidate capabilities:",
                ", ".join(match["id"] for match in item.get("retrieval_candidates", [])),
                "",
                "Top capabilities:",
                ", ".join(match["id"] for match in item["retrieved_capabilities"]),
                "",
                "Reranking:",
                item.get("reranking", {}).get("reasoning", ""),
                "",
                "Grounding summary:",
                analysis.get("grounding_summary", ""),
                "",
                "Response:",
                item["generated_response"]["response"],
                "",
            ]
        )

        if item["generated_response"].get("key_capabilities"):
            lines.extend(
                ["Key Capabilities:"]
                + [f"- {value}" for value in item["generated_response"]["key_capabilities"]]
                + [""]
            )

        if analysis.get("strengths"):
            lines.extend(["Strengths:"] + [f"- {value}" for value in analysis["strengths"]] + [""])

        if analysis.get("gaps"):
            lines.extend(["Gaps:"] + [f"- {value}" for value in analysis["gaps"]] + [""])

        if item["generated_response"]["gap"]:
            lines.extend(["Gap statement:", item["generated_response"]["gap"], ""])

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
