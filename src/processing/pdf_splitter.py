"""Split large PDFs into smaller chunks for downstream OCR processing."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from PyPDF2 import PdfReader, PdfWriter


def split_pdf(input_path: str, output_dir: str, chunk_size: int = 30) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input PDF not found: {input_file}")

    reader = PdfReader(str(input_file))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"Input PDF has no pages: {input_file}")

    os.makedirs(output_dir, exist_ok=True)

    file_paths: List[str] = []
    stem = input_file.stem

    for start_page in range(0, total_pages, chunk_size):
        writer = PdfWriter()
        end_page = min(start_page + chunk_size, total_pages)

        for page_number in range(start_page, end_page):
            writer.add_page(reader.pages[page_number])

        output_path = Path(output_dir) / f"{stem}_chunk_{(start_page // chunk_size) + 1}.pdf"
        with output_path.open("wb") as output_file:
            writer.write(output_file)

        file_paths.append(str(output_path))

    return file_paths

