from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from docx import Document
from docx.text.paragraph import Paragraph

from resume_app.docx.blocks import iter_document_paragraphs
from resume_app.docx.heading_utils import normalize_section_line, paragraph_is_headingish
from resume_app.docx.paragraph_edit import bullet_plain_text, looks_like_manual_bullet

# Section start: heading or short line containing these (case-insensitive)
_EXPERIENCE_START = re.compile(
    r"\b(work\s+experience|professional\s+experience|employment\s+history|relevant\s+experience|career\s+history|experience)\b",
    re.I,
)

# Headings that typically end the experience block
_SECTION_END = re.compile(
    r"\b(education|academic|skills|technical\s+skills|projects|certifications?|licenses?|"
    r"publications?|awards|honors|volunteer|references|summary|objective|profile|interests)\b",
    re.I,
)


@dataclass
class ExperienceBulletTarget:
    paragraph: Paragraph
    plain_text: str


@dataclass
class DocxExperienceMap:
    """Ordered experience bullets to rewrite; paragraph objects stay bound to the open document."""

    bullets: List[ExperienceBulletTarget]

    def plain_texts(self) -> List[str]:
        return [b.plain_text for b in self.bullets]


def _starts_experience_section(paragraph: Paragraph) -> bool:
    t = normalize_section_line(paragraph.text or "")
    if not t:
        return False
    return bool(_EXPERIENCE_START.search(t))


def _ends_experience_section(paragraph: Paragraph) -> bool:
    if not paragraph_is_headingish(paragraph):
        return False
    t = normalize_section_line(paragraph.text or "")
    if _starts_experience_section(paragraph):
        return False
    return bool(_SECTION_END.search(t))


def find_experience_bullets(document: Document) -> DocxExperienceMap:
    """
    Locate experience-section bullet paragraphs in reading order.
    Heuristic: after an experience header until the next major section header.
    """
    paragraphs: List[Paragraph] = list(iter_document_paragraphs(document))
    in_experience = False
    targets: List[ExperienceBulletTarget] = []

    for p in paragraphs:
        if not in_experience:
            if paragraph_is_headingish(p) and _starts_experience_section(p):
                in_experience = True
            continue

        if _ends_experience_section(p):
            in_experience = False
            continue

        if looks_like_manual_bullet(p):
            plain = bullet_plain_text(p)
            if plain:
                targets.append(ExperienceBulletTarget(paragraph=p, plain_text=plain))

    return DocxExperienceMap(bullets=targets)
