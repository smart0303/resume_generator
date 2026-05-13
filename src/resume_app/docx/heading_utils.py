"""Shared heuristics for resume section headings (DOCX)."""

from __future__ import annotations

from docx.text.paragraph import Paragraph


def normalize_section_line(s: str) -> str:
    return " ".join(s.split()).strip()


def paragraph_is_headingish(paragraph: Paragraph) -> bool:
    style = paragraph.style and paragraph.style.name or ""
    if style.startswith("Heading"):
        return True
    if style.startswith("Title"):
        return True
    t = normalize_section_line(paragraph.text or "")
    if not t or len(t) > 72:
        return False
    if t.isupper() and len(t) >= 4:
        return True
    if t.istitle() and len(t.split()) <= 6 and not t.endswith("."):
        return True
    return False
