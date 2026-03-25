"""Export requirement responses to a Word document."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from docx import Document


def _add_key_value_paragraph(document: Document, label: str, value: Optional[str]) -> None:
    if value:
        document.add_paragraph(f"{label}: {value}")


def build_word_document(results: Iterable[Dict[str, Any]]) -> bytes:
    document = Document()
    document.add_heading("RFX Response Document", 0)

    for index, item in enumerate(results, start=1):
        generated = item.get("generated_response", {})
        classification = item.get("classification", {})
        coverage = item.get("coverage", {})

        document.add_heading(f"Requirement {index}", level=1)
        document.add_paragraph(item.get("text", ""))
        _add_key_value_paragraph(document, "Category", classification.get("category"))
        _add_key_value_paragraph(document, "Complexity", str(classification.get("complexity", "")))
        _add_key_value_paragraph(document, "Fit", generated.get("fit"))
        _add_key_value_paragraph(document, "Coverage", coverage.get("flag"))
        _add_key_value_paragraph(document, "Confidence", coverage.get("confidence"))

        document.add_heading("Response", level=2)
        document.add_paragraph(generated.get("response", ""))

        key_capabilities = generated.get("key_capabilities", [])
        if key_capabilities:
            document.add_heading("Key Capabilities", level=2)
            for capability in key_capabilities:
                document.add_paragraph(str(capability), style="List Bullet")

        gap = generated.get("gap")
        if gap:
            document.add_heading("Gap Statement", level=2)
            document.add_paragraph(gap)

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export_to_word(results: List[Dict[str, Any]], output_path: str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(build_word_document(results))
    return path
