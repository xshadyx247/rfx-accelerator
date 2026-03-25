from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from google.api_core import exceptions as google_exceptions

from src.matching.gemini_client import generate_text
from src.matching.embed_capabilities import build_vertex_records
from src.matching.pipeline import run_matching_pipeline
from src.matching.requirement_classifier import classify_requirement, classify_requirements_payload
from src.matching.retrieval import (
    apply_hybrid_keyword_fusion,
    assess_retrieval_coverage,
    resolve_deployed_index_id,
    retrieve_capabilities_for_requirement,
)
from src.matching.response_generator import (
    build_synthesis_prompt,
    generate_requirement_response,
    rerank_capabilities,
)
from src.matching.vector_search import dot_product, normalize, search_capabilities, search_capabilities_hybrid


class RequirementClassifierTests(unittest.TestCase):
    def test_classify_requirement_parses_json_response(self) -> None:
        def fake_generator(*args, **kwargs) -> str:
            return '{"category": "Functional", "complexity": 4}'

        result = classify_requirement("The platform must support REST APIs.", generator=fake_generator)
        self.assertEqual(result["category"], "Functional")
        self.assertEqual(result["complexity"], 4)

    def test_classify_requirement_falls_back_on_invalid_json(self) -> None:
        def fake_generator(*args, **kwargs) -> str:
            return "not json"

        result = classify_requirement("The vendor shall comply with policy.", generator=fake_generator)
        self.assertEqual(result, {"category": "Unknown", "complexity": 3})

    def test_classify_requirements_payload_includes_timing(self) -> None:
        payload = {
            "requirements": [
                {
                    "block_id": "REQ-1",
                    "text": "The platform must support REST APIs.",
                    "is_requirement": True,
                }
            ]
        }

        def fake_generator(*args, **kwargs) -> str:
            return '{"category": "Functional", "complexity": 4}'

        result = classify_requirements_payload(payload, generator=fake_generator)
        self.assertIn("timing_summary", result)
        self.assertIn("classification_total_seconds", result["timing_summary"])
        self.assertIn("timing", result["requirements"][0])
        self.assertIn("classification_seconds", result["requirements"][0]["timing"])


class GeminiClientTests(unittest.TestCase):
    def test_generate_text_falls_back_when_selected_model_is_unavailable(self) -> None:
        class FakeResponse:
            text = "fallback output"

        class FakeModel:
            def generate_content(self, prompt: str) -> FakeResponse:
                return FakeResponse()

        call_models: list[str] = []

        def fake_get_generation_model_cached(project_id, location, generation_model):
            call_models.append(generation_model)
            if generation_model == "gemini-2.5-pro":
                raise google_exceptions.NotFound("Publisher Model not found")
            return FakeModel()

        with patch("src.matching.gemini_client._get_generation_model_cached", side_effect=fake_get_generation_model_cached):
            result = generate_text(
                "Hello",
                project_id="rfx-accelerator-parth",
                location="asia-south1",
                generation_model="gemini-2.5-pro",
            )

        self.assertEqual(result, "fallback output")
        self.assertEqual(call_models, ["gemini-2.5-pro", "gemini-2.5-flash"])


class VectorSearchTests(unittest.TestCase):
    def test_normalize_and_dot_product(self) -> None:
        self.assertEqual(normalize([0.0, 0.0]), [0.0, 0.0])
        self.assertAlmostEqual(dot_product(normalize([2.0, 0.0]), normalize([1.0, 0.0])), 1.0)
        self.assertAlmostEqual(dot_product(normalize([1.0, 0.0]), normalize([0.0, 1.0])), 0.0)

    def test_search_capabilities_ranks_highest_score_first(self) -> None:
        results = search_capabilities(
            normalize([1.0, 0.0]),
            [
                {"id": "a.txt", "topic": "a", "text": "A", "embedding": normalize([1.0, 0.0]), "normalized": True},
                {"id": "b.txt", "topic": "b", "text": "B", "embedding": normalize([0.0, 1.0]), "normalized": True},
            ],
            top_k=1,
        )
        self.assertEqual(results[0]["id"], "a.txt")

    def test_search_capabilities_hybrid_uses_keyword_overlap(self) -> None:
        results = search_capabilities_hybrid(
            "The platform must support sla reporting",
            normalize([1.0, 0.0]),
            [
                {
                    "id": "generic.txt",
                    "topic": "generic",
                    "text": "General platform support details.",
                    "embedding": normalize([1.0, 0.0]),
                    "normalized": True,
                },
                {
                    "id": "sla.txt",
                    "topic": "sla",
                    "text": "SLA reporting and uptime commitments.",
                    "embedding": normalize([0.9, 0.1]),
                    "normalized": True,
                },
            ],
            top_k=1,
            semantic_weight=0.2,
            keyword_weight=0.8,
        )
        self.assertEqual(results[0]["id"], "sla.txt")
        self.assertGreater(results[0]["keyword_score"], 0.0)

    def test_vertex_retrieval_maps_ids_back_to_capability_text(self) -> None:
        class FakeDatapoint:
            def __init__(self, datapoint_id: str) -> None:
                self.datapoint_id = datapoint_id

        class FakeNeighbor:
            def __init__(self, datapoint_id: str, distance: float) -> None:
                self.datapoint = FakeDatapoint(datapoint_id)
                self.distance = distance

        with patch("src.matching.retrieval.embed_text", return_value=[1.0, 0.0]), patch(
            "src.matching.retrieval.vertex_search",
            return_value=[FakeNeighbor("integration.txt", 0.93)],
        ):
            results = retrieve_capabilities_for_requirement(
                {
                    "text": "The solution must support REST APIs.",
                    "classification": {"category": "Functional", "complexity": 3},
                },
                [
                    {
                        "id": "integration.txt",
                        "topic": "integration",
                        "text": "Supports REST API integration.",
                        "embedding": [1.0, 0.0],
                        "normalized": True,
                    }
                ],
                top_k=1,
                project_id="rfx-accelerator-parth",
                location="asia-south1",
                retrieval_backend="vertex",
                vertex_endpoint_id="7863856695435329536",
                vertex_deployed_index_id="rfx-capability-deployment",
            )

        self.assertEqual(results[0]["id"], "integration.txt")
        self.assertEqual(results[0]["text"], "Supports REST API integration.")
        self.assertLess(results[0]["score"], 0.93)
        self.assertGreaterEqual(results[0]["keyword_score"], 0.0)

    def test_vertex_hybrid_fusion_promotes_exact_term_matches(self) -> None:
        fused = apply_hybrid_keyword_fusion(
            "The system must support OAuth2 and SAML authentication.",
            [
                {
                    "id": "generic_security.txt",
                    "topic": "security",
                    "text": "Strong enterprise security controls and governance.",
                    "semantic_score": 0.82,
                    "score": 0.82,
                },
                {
                    "id": "access_control.txt",
                    "topic": "access_control",
                    "text": "Supports OAuth2, SAML, and role-based access control.",
                    "semantic_score": 0.79,
                    "score": 0.79,
                },
            ],
            top_k=1,
            semantic_weight=0.7,
            keyword_weight=0.3,
        )
        self.assertEqual(fused[0]["id"], "access_control.txt")
        self.assertGreater(fused[0]["keyword_score"], 0.0)

    def test_resolve_deployed_index_id_accepts_display_name(self) -> None:
        class FakeDeployedIndex:
            def __init__(self, index_id: str, display_name: str) -> None:
                self.id = index_id
                self.display_name = display_name

        class FakeResource:
            def __init__(self) -> None:
                self.deployed_indexes = [
                    FakeDeployedIndex("rfx_capability_deployment_1774338992043", "rfx-capability-deployment")
                ]

        class FakeEndpoint:
            def __init__(self) -> None:
                self.gca_resource = FakeResource()

        resolved = resolve_deployed_index_id(FakeEndpoint(), "rfx-capability-deployment")
        self.assertEqual(resolved, "rfx_capability_deployment_1774338992043")

    def test_assess_retrieval_coverage_flags_low_coverage(self) -> None:
        coverage = assess_retrieval_coverage(
            [
                {"id": "support.txt", "score": 0.61},
                {"id": "governance.txt", "score": 0.55},
                {"id": "sla.txt", "score": 0.48},
            ],
            threshold=0.75,
        )
        self.assertEqual(coverage["flag"], "LOW_COVERAGE")
        self.assertEqual(coverage["confidence"], "LOW")
        self.assertLess(coverage["weighted_score"], 0.75)
        self.assertGreater(coverage["score_gap"], 0.0)


class ResponseGeneratorTests(unittest.TestCase):
    def test_rerank_capabilities_selects_requested_subset(self) -> None:
        def fake_generator(prompt: str, **kwargs) -> str:
            return json.dumps(
                {
                    "selected_ids": ["b.txt", "a.txt"],
                    "reasoning": "B is more direct than A.",
                }
            )

        reranked = rerank_capabilities(
            {
                "text": "The solution must support REST APIs.",
                "classification": {"category": "Functional", "complexity": 3},
            },
            [
                {"id": "a.txt", "text": "General integration capability.", "score": 0.82},
                {"id": "b.txt", "text": "Direct REST API capability.", "score": 0.81},
                {"id": "c.txt", "text": "Generic support capability.", "score": 0.79},
            ],
            final_top_k=2,
            generator=fake_generator,
        )

        self.assertEqual(reranked["selected_ids"], ["b.txt", "a.txt"])

    def test_generate_requirement_response_runs_analysis_then_synthesis(self) -> None:
        calls: list[str] = []

        def fake_generator(prompt: str, **kwargs) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps(
                    {
                        "fit": "High",
                        "matched_capabilities": ["integration.txt"],
                        "strengths": ["Supports REST API integration."],
                        "gaps": [],
                        "grounding_summary": "Integration support is directly covered.",
                    }
                )
            return json.dumps(
                {
                    "response": "Our platform supports REST API integration through secure interfaces.",
                    "key_capabilities": ["integration.txt"],
                    "fit": "High",
                    "gap": "",
                }
            )

        result = generate_requirement_response(
            {
                "text": "The solution must support REST APIs.",
                "classification": {"category": "Functional", "complexity": 3},
            },
            [{"id": "integration.txt", "text": "Supports REST API integration.", "score": 0.95}],
            generator=fake_generator,
        )

        self.assertEqual(len(calls), 2)
        self.assertEqual(result["fit"], "High")
        self.assertEqual(result["key_capabilities"], ["integration.txt"])
        self.assertIn("analysis", result)
        self.assertEqual(result["analysis"]["matched_capabilities"], ["integration.txt"])

    def test_generate_requirement_response_caps_confidence_when_coverage_is_low(self) -> None:
        calls: list[str] = []

        def fake_generator(prompt: str, **kwargs) -> str:
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps(
                    {
                        "fit": "High",
                        "matched_capabilities": ["integration.txt"],
                        "strengths": ["Strong technical overlap."],
                        "gaps": [],
                        "grounding_summary": "Overlap exists but coverage is limited.",
                    }
                )
            return json.dumps(
                {
                    "response": "Formal paragraph.",
                    "key_capabilities": ["pricing_model.txt"],
                    "fit": "High",
                    "gap": "",
                }
            )

        result = generate_requirement_response(
            {
                "text": "Provide pricing model details.",
                "classification": {"category": "Commercial", "complexity": 2},
            },
            [{"id": "pricing_model.txt", "text": "Commercial pricing capability.", "score": 0.62}],
            coverage={
                "flag": "LOW_COVERAGE",
                "max_score": 0.62,
                "weighted_score": 0.62,
                "score_gap": 0.02,
                "threshold": 0.75,
                "confidence": "LOW",
            },
            generator=fake_generator,
        )

        self.assertEqual(result["fit"], "Medium")

    def test_build_synthesis_prompt_includes_selected_tone(self) -> None:
        prompt = build_synthesis_prompt(
            {
                "text": "The solution must support REST APIs.",
                "classification": {"category": "Functional", "complexity": 3},
            },
            {
                "fit": "High",
                "matched_capabilities": ["integration.txt"],
                "strengths": ["Supports REST API integration."],
                "gaps": [],
                "grounding_summary": "Direct capability match.",
            },
            {"flag": "OK", "max_score": 0.91, "weighted_score": 0.88},
            tone="Technical",
        )

        self.assertIn("detailed, technical tone", prompt)


class MatchingPipelineTests(unittest.TestCase):
    def test_build_vertex_records_strips_local_only_fields(self) -> None:
        records = build_vertex_records(
            [
                {
                    "id": "data_security.txt",
                    "topic": "data_security",
                    "text": "Security capability text.",
                    "embedding": [0.1, 0.2],
                    "normalized": True,
                }
            ]
        )
        self.assertEqual(records, [{"id": "data_security.txt", "embedding": [0.1, 0.2]}])

    def test_run_matching_pipeline_writes_expected_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            capabilities_dir = root / "capabilities"
            capabilities_dir.mkdir()
            (capabilities_dir / "integration.txt").write_text("Supports REST API integration.", encoding="utf-8")
            (capabilities_dir / "sla.txt").write_text("Provides 99.9 uptime SLA.", encoding="utf-8")

            requirements_path = root / "requirements.json"
            requirements_path.write_text(
                json.dumps(
                    {
                        "requirements": [
                            {
                                "block_id": "REQ-1",
                                "heading": "Integrations",
                                "text": "The solution must support REST APIs.",
                                "keywords": ["must"],
                                "is_requirement": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            classification_output = root / "classified.json"
            capability_index = root / "capabilities.jsonl"
            output_path = root / "responses.json"
            markdown_output = root / "responses.md"

            with patch("src.matching.pipeline.classify_requirements_payload") as mock_classify, patch(
                "src.matching.pipeline.build_embeddings"
            ) as mock_build_embeddings, patch(
                "src.matching.pipeline.load_capability_index"
            ) as mock_load_capability_index, patch(
                "src.matching.pipeline.retrieve_capabilities_for_requirement"
            ) as mock_retrieve, patch(
                "src.matching.pipeline.rerank_capabilities"
            ) as mock_rerank, patch(
                "src.matching.pipeline.generate_requirement_response"
            ) as mock_generate:
                mock_classify.return_value = {
                    "source_requirement_count": 1,
                    "classified_requirement_count": 1,
                    "categories": {"Functional": 1},
                    "timing_summary": {"classification_total_seconds": 0.11},
                    "requirements": [
                        {
                            "block_id": "REQ-1",
                            "heading": "Integrations",
                            "text": "The solution must support REST APIs.",
                            "keywords": ["must"],
                            "classification": {"category": "Functional", "complexity": 3},
                            "timing": {"classification_seconds": 0.11},
                        }
                    ],
                }
                mock_build_embeddings.side_effect = lambda *args, **kwargs: capability_index.write_text("", encoding="utf-8")
                mock_load_capability_index.return_value = [
                    {
                        "id": "integration.txt",
                        "topic": "integration",
                        "text": "Supports REST API integration.",
                        "embedding": [1.0, 0.0],
                        "normalized": True,
                    }
                ]
                mock_retrieve.return_value = [
                    {
                        "id": "integration.txt",
                        "topic": "integration",
                        "text": "Supports REST API integration.",
                        "score": 0.99,
                        "semantic_score": 0.87,
                        "keyword_score": 0.65,
                    }
                ]
                mock_rerank.return_value = {
                    "selected_ids": ["integration.txt"],
                    "selected_capabilities": mock_retrieve.return_value,
                    "reasoning": "The integration capability is the strongest direct match.",
                }
                mock_generate.return_value = {
                    "response": "Our platform supports REST API integration with secure interfaces.",
                    "key_capabilities": ["integration.txt"],
                    "fit": "High",
                    "gap": "",
                    "analysis": {"grounding_summary": "The integration capability directly matches the requirement."},
                    "coverage": {"flag": "OK", "max_score": 0.99, "weighted_score": 0.99, "score_gap": 0.12, "threshold": 0.75},
                }

                payload = run_matching_pipeline(
                    requirements_input=str(requirements_path),
                    capability_dir=str(capabilities_dir),
                    capability_index=str(capability_index),
                    output=str(output_path),
                    markdown_output=str(markdown_output),
                    classification_output=str(classification_output),
                    top_k=5,
                    final_top_k=3,
                    coverage_threshold=0.75,
                    semantic_weight=0.6,
                    keyword_weight=0.4,
                    tone="Technical",
                    rebuild_capability_index=True,
                )

            self.assertEqual(payload["requirement_count"], 1)
            self.assertEqual(payload["retrieval_mode"], "hybrid")
            self.assertEqual(payload["top_k"], 5)
            self.assertEqual(payload["final_top_k"], 3)
            self.assertEqual(payload["retrieval_weights"]["semantic_weight"], 0.6)
            self.assertEqual(payload["generation"]["tone"], "Technical")
            self.assertIn("timing_summary", payload)
            self.assertIn("classification_total_seconds", payload["timing_summary"])
            self.assertIn("timing", payload["results"][0])
            self.assertIn("retrieval_seconds", payload["results"][0]["timing"])
            self.assertTrue(classification_output.exists())
            self.assertTrue(output_path.exists())
            self.assertTrue(markdown_output.exists())


if __name__ == "__main__":
    unittest.main()
