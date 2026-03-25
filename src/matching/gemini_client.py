"""Gemini and embedding client helpers for the requirement matching pipeline."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

import vertexai
from google.api_core import exceptions as google_exceptions
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel


DEFAULT_GENERATION_MODEL = os.getenv("RFX_GEMINI_MODEL", "gemini-2.5-flash")
DEFAULT_EMBEDDING_MODEL = os.getenv("RFX_EMBEDDING_MODEL", "text-embedding-004")
DEFAULT_LOCATION = os.getenv("GEMINI_LOCATION") or os.getenv("DOCUMENTAI_LOCATION", "asia-south1")
@dataclass(frozen=True)
class GeminiSettings:
    project_id: Optional[str] = None
    location: str = DEFAULT_LOCATION
    generation_model: str = DEFAULT_GENERATION_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


def _get_legacy_genai():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        import google.generativeai as legacy_genai  # type: ignore

    return legacy_genai


def resolve_settings(
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> GeminiSettings:
    resolved_project_id = (
        project_id
        or os.getenv("PROJECT_ID")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GOOGLE_PROJECT_ID")
    )
    return GeminiSettings(
        project_id=resolved_project_id,
        location=location or DEFAULT_LOCATION,
        generation_model=generation_model or DEFAULT_GENERATION_MODEL,
        embedding_model=embedding_model or DEFAULT_EMBEDDING_MODEL,
    )


@lru_cache(maxsize=8)
def _get_generation_model_cached(
    project_id: Optional[str],
    location: str,
    generation_model: str,
) -> GenerativeModel:
    if not project_id:
        raise ValueError(
            "Gemini generation requires a GCP project id. Set PROJECT_ID or GOOGLE_CLOUD_PROJECT, "
            "or pass --project-id when running the AI matching pipeline."
        )

    vertexai.init(project=project_id, location=location)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return GenerativeModel(generation_model)


@lru_cache(maxsize=8)
def _get_embedding_model_cached(
    project_id: Optional[str],
    location: str,
    embedding_model: str,
) -> TextEmbeddingModel:
    if not project_id:
        raise ValueError(
            "Gemini embeddings require a GCP project id. Set PROJECT_ID or GOOGLE_CLOUD_PROJECT, "
            "or pass --project-id when running the AI matching pipeline."
        )

    vertexai.init(project=project_id, location=location)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return TextEmbeddingModel.from_pretrained(embedding_model)


def init_gemini(
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> GenerativeModel:
    settings = resolve_settings(project_id=project_id, location=location, generation_model=generation_model)
    return _get_generation_model_cached(settings.project_id, settings.location, settings.generation_model)


def _generate_with_vertex_model(
    *,
    prompt: str,
    project_id: Optional[str],
    location: str,
    generation_model: str,
) -> str:
    model = _get_generation_model_cached(project_id, location, generation_model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        response = model.generate_content(prompt)
    return getattr(response, "text", "").strip()


def _is_unavailable_generation_model_error(exc: Exception) -> bool:
    if isinstance(exc, google_exceptions.NotFound):
        return True

    message = str(exc).lower()
    return "publisher model" in message and ("not found" in message or "does not have access" in message)


def generate_text(
    prompt: str,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    generation_model: Optional[str] = None,
) -> str:
    settings = resolve_settings(project_id=project_id, location=location, generation_model=generation_model)

    try:
        return _generate_with_vertex_model(
            prompt=prompt,
            project_id=settings.project_id,
            location=settings.location,
            generation_model=settings.generation_model,
        )
    except Exception as exc:
        if (
            settings.generation_model != DEFAULT_GENERATION_MODEL
            and _is_unavailable_generation_model_error(exc)
        ):
            return _generate_with_vertex_model(
                prompt=prompt,
                project_id=settings.project_id,
                location=settings.location,
                generation_model=DEFAULT_GENERATION_MODEL,
            )

        if not os.getenv("GOOGLE_API_KEY"):
            raise

        legacy_genai = _get_legacy_genai()
        legacy_genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        fallback_model = (
            DEFAULT_GENERATION_MODEL
            if _is_unavailable_generation_model_error(exc) and settings.generation_model != DEFAULT_GENERATION_MODEL
            else settings.generation_model
        )
        model = legacy_genai.GenerativeModel(fallback_model)
        response = model.generate_content(prompt)
        return getattr(response, "text", "").strip()


def embed_text(
    text: str,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> List[float]:
    settings = resolve_settings(project_id=project_id, location=location, embedding_model=embedding_model)

    try:
        model = _get_embedding_model_cached(settings.project_id, settings.location, settings.embedding_model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            embedding = model.get_embeddings([text])[0]
        return list(embedding.values)
    except Exception:
        if not os.getenv("GOOGLE_API_KEY"):
            raise

        legacy_genai = _get_legacy_genai()
        legacy_genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        response = legacy_genai.embed_content(model=f"models/{settings.embedding_model}", content=text)
        return list(response["embedding"])
