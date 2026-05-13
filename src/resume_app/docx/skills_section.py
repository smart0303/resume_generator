from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from docx import Document
from docx.text.paragraph import Paragraph

from resume_app.docx.blocks import iter_document_paragraphs
from resume_app.docx.heading_utils import normalize_section_line, paragraph_is_headingish

_SKILLS_START = re.compile(
    r"\b(technical\s+skills|key\s+skills|core\s+skills|skills|technologies|"
    r"tech\s+stack|programming\s+languages|tools\s+(&|and)\s+technologies|"
    r"core\s+competencies|expertise)\b",
    re.I,
)

_SKILLS_SECTION_END = re.compile(
    r"\b(work\s+experience|professional\s+experience|employment\s+history|relevant\s+experience|"
    r"career\s+history|experience|education|academic|projects|certifications?|licenses?|"
    r"publications?|awards|honors|volunteer|references|interests|summary|profile|objective|"
    r"professional\s+summary)\b",
    re.I,
)


def _starts_skills_section(paragraph: Paragraph) -> bool:
    t = normalize_section_line(paragraph.text or "")
    if not t:
        return False
    return bool(_SKILLS_START.search(t))


def _ends_skills_section(paragraph: Paragraph) -> bool:
    if not paragraph_is_headingish(paragraph):
        return False
    t = normalize_section_line(paragraph.text or "")
    if _starts_skills_section(paragraph):
        return False
    return bool(_SKILLS_SECTION_END.search(t))


@dataclass
class SkillsParagraphTarget:
    paragraph: Paragraph
    plain_text: str


@dataclass
class DocxSkillsMap:
    paragraphs: List[SkillsParagraphTarget]

    def plain_texts(self) -> List[str]:
        return [p.plain_text for p in self.paragraphs]


def find_skills_paragraphs(document: Document) -> DocxSkillsMap:
    """
    Body lines under a Skills / Technical Skills / Technologies-style header until the next major section.
    """
    paragraphs: List[Paragraph] = list(iter_document_paragraphs(document))
    in_skills = False
    targets: List[SkillsParagraphTarget] = []

    for p in paragraphs:
        if not in_skills:
            if paragraph_is_headingish(p) and _starts_skills_section(p):
                in_skills = True
            continue

        if _ends_skills_section(p):
            in_skills = False
            continue

        raw = (p.text or "").strip()
        if not raw:
            continue
        if paragraph_is_headingish(p):
            continue
        targets.append(SkillsParagraphTarget(paragraph=p, plain_text=raw))

    return DocxSkillsMap(paragraphs=targets)
