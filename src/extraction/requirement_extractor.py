"""Extract requirement-style statements from rfx_parser JSON output."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.utils.helpers import get_project_root


SECTION_HEADER_PATTERN = re.compile(
    r"(?im)^(?P<number>(?:section\s+)?\d+(?:\.\d+)*[.)]?)\s+(?P<title>[^\n]+?)\s*$"
)
REQUIREMENT_PATTERN = re.compile(
    r"\b(shall|must|required|mandatory|will be required|is required to)\b",
    re.IGNORECASE,
)
CLAUSE_SPLIT_PATTERN = re.compile(r"\n\s*\n|(?<=[.;:])\s+(?=[A-Z0-9(])")
PROJECT_ROOT = get_project_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read rfx_parser JSON output, split OCR text into numbered sections and review "
            "blocks, and extract requirement-style statements."
        )
    )
    parser.add_argument("--input", required=True, help="Path to rfx_parser JSON output")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.json"),
        help="JSON output path. Defaults to data/outputs/requirements.json.",
    )
    parser.add_argument(
        "--markdown-output",
        default=str(PROJECT_ROOT / "data" / "outputs" / "requirements.md"),
        help="Markdown output path. Defaults to data/outputs/requirements.md.",
    )
    return parser.parse_args()


def load_input_payload(input_path: Path) -> Dict[str, Any]:
    try:
        return json.loads(input_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Input file not found: {input_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Input file is not valid JSON: {input_path}") from exc


def extract_source_text(payload: Dict[str, Any]) -> str:
    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        return text

    blocks = payload.get("blocks")
    if isinstance(blocks, list):
        block_texts = [
            block.get("text", "").strip()
            for block in blocks
            if isinstance(block, dict) and isinstance(block.get("text"), str) and block.get("text").strip()
        ]
        if block_texts:
            return "\n\n".join(block_texts)

    raise ValueError(
        "Unsupported parser JSON shape: expected a non-empty top-level 'text' field "
        "or a 'blocks' array containing objects with non-empty 'text' values."
    )


def normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def split_numbered_sections(text: str) -> List[Dict[str, str]]:
    if not text:
        return []

    matches = list(SECTION_HEADER_PATTERN.finditer(text))
    if not matches:
        return fallback_paragraph_sections(text)

    sections: List[Dict[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_number = match.group("number").strip()
        heading = match.group("title").strip()
        content = text[start:end].strip()
        sections.append(
            {
                "section_number": section_number,
                "heading": heading,
                "content": content,
            }
        )

    return sections if sections else fallback_paragraph_sections(text)


def fallback_paragraph_sections(text: str) -> List[Dict[str, str]]:
    paragraphs = [chunk.strip() for chunk in re.split(r"\n\s*\n", text) if chunk.strip()]
    return [
        {
            "section_number": f"BLOCK-{index}",
            "heading": "",
            "content": paragraph,
        }
        for index, paragraph in enumerate(paragraphs, start=1)
    ]


def split_section_into_blocks(section: Dict[str, str]) -> List[Dict[str, str]]:
    content = section["content"].strip()
    if not content:
        return []

    pieces = [piece.strip(" \n\t-") for piece in CLAUSE_SPLIT_PATTERN.split(content) if piece.strip()]
    blocks: List[Dict[str, str]] = []

    for index, piece in enumerate(pieces, start=1):
        section_number = section["section_number"]
        if section_number.startswith("BLOCK-"):
            block_id = f"{section_number}-{index}"
        else:
            block_id = f"{section_number}-{index}"

        blocks.append(
            {
                "block_id": block_id,
                "section_number": section_number,
                "heading": section["heading"],
                "text": piece,
            }
        )

    return blocks


def detect_keywords(text: str) -> List[str]:
    matches = {match.group(0).lower() for match in REQUIREMENT_PATTERN.finditer(text)}
    return sorted(matches)


def build_extraction_payload(source_text: str) -> Dict[str, Any]:
    normalized = normalize_text(source_text)
    if not normalized:
        return {
            "section_count": 0,
            "block_count": 0,
            "requirement_count": 0,
            "blocks": [],
            "requirements": [],
        }

    sections = split_numbered_sections(normalized)
    all_blocks: List[Dict[str, Any]] = []
    requirements: List[Dict[str, Any]] = []

    for section in sections:
        for block in split_section_into_blocks(section):
            keywords = detect_keywords(block["text"])
            enriched_block: Dict[str, Any] = {
                **block,
                "is_requirement": bool(keywords),
                "keywords": keywords,
            }
            all_blocks.append(enriched_block)
            if keywords:
                requirements.append(enriched_block)

    return {
        "section_count": len(sections),
        "block_count": len(all_blocks),
        "requirement_count": len(requirements),
        "blocks": all_blocks,
        "requirements": requirements,
    }


def write_json_output(output_path: Path, payload: Dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_markdown_output(output_path: Path, payload: Dict[str, Any]) -> None:
    lines = [
        "# Extracted Requirements",
        "",
        f"- Sections scanned: {payload['section_count']}",
        f"- Blocks scanned: {payload['block_count']}",
        f"- Requirements found: {payload['requirement_count']}",
        "",
    ]

    if not payload["requirements"]:
        lines.extend(
            [
                "No requirement-style statements were detected.",
                "",
            ]
        )
    else:
        for item in payload["requirements"]:
            heading_suffix = f" - {item['heading']}" if item["heading"] else ""
            lines.extend(
                [
                    f"## {item['block_id']}{heading_suffix}",
                    "",
                    f"Keywords: {', '.join(item['keywords'])}",
                    "",
                    item["text"],
                    "",
                ]
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    markdown_output_path = Path(args.markdown_output)

    payload = load_input_payload(input_path)
    source_text = extract_source_text(payload)
    extraction_payload = build_extraction_payload(source_text)

    write_json_output(output_path, extraction_payload)
    write_markdown_output(markdown_output_path, extraction_payload)

    print(
        json.dumps(
            {
                "output": str(output_path),
                "markdown_output": str(markdown_output_path),
                "section_count": extraction_payload["section_count"],
                "block_count": extraction_payload["block_count"],
                "requirement_count": extraction_payload["requirement_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"requirement_extractor failed: {exc}", file=sys.stderr)
        raise
