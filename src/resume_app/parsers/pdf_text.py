"""Extract plain text from PDF for analysis (layout is not preserved in XML)."""

from __future__ import annotations

import fitz  # PyMuPDF


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 32) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        parts: list[str] = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                parts.append("\n[Additional pages omitted]\n")
                break
            parts.append(page.get_text("text") or "")
        return "\n".join(parts).strip()
    finally:
        doc.close()
