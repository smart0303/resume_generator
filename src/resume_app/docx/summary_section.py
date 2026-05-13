from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from docx import Document
from docx.text.paragraph import Paragraph

from resume_app.docx.blocks import iter_document_paragraphs
from resume_app.docx.heading_utils import normalize_section_line, paragraph_is_headingish

# Section title contains one of these (heading-ish line)
_SUMMARY_START = re.compile(
    r"\b(professional\s+summary|executive\s+summary|career\s+summary|summary|profile|"
    r"career\s+objective|objective|about\s+me|overview|highlights)\b",
    re.I,
)

# Next major section after summary / profile block
_SUMMARY_SECTION_END = re.compile(
    r"\b(work\s+experience|professional\s+experience|employment\s+history|relevant\s+experience|"
    r"career\s+history|experience|education|academic|skills|technical\s+skills|projects|"
    r"certifications?|licenses?|publications?|awards|honors|volunteer|references|interests|"
    r"core\s+competencies)\b",
    re.I,
)

# Whole-line section titles in Normal/sentence case (not caught by paragraph_is_headingish).
_SUMMARY_TITLE_LINE = re.compile(
    r"^(?:"
    r"professional\s+summary|executive\s+summary|career\s+summary|qualifications?\s+summary|"
    r"professional\s+profile|career\s+objective|personal\s+statement|"
    r"value\s+proposition|key\s+qualifications|areas?\s+of\s+expertise|about\s+me|"
    r"summary|profile|objective|overview|highlights"
    r")\s*:?\.?\s*$",
    re.I,
)

# Plain one-line following section titles (sentence case / Normal style).
_SUMMARY_SECTION_END_LINE = re.compile(
    r"^(?:work\s+experience|professional\s+experience|employment\s+history|relevant\s+experience|"
    r"career\s+history|experience|education(?:\s+and\s+training)?|academic|skills|technical\s+skills|projects|"
    r"certifications?|licenses?|publications?|awards|honors|volunteer|references|interests|"
    r"core\s+competencies)\s*:?\.?\s*$",
    re.I,
)


def _starts_summary_section(paragraph: Paragraph) -> bool:
    t = normalize_section_line(paragraph.text or "")
    if not t:
        return False
    return bool(_SUMMARY_START.search(t))


def _ends_summary_section(paragraph: Paragraph) -> bool:
    t = normalize_section_line(paragraph.text or "")
    if not t or _SUMMARY_TITLE_LINE.match(t):
        return False
    if len(t) <= 64 and len(t.split()) <= 8 and _SUMMARY_SECTION_END_LINE.match(t):
        return True
    if not paragraph_is_headingish(paragraph):
        return False
    if _starts_summary_section(paragraph):
        return False
    return bool(_SUMMARY_SECTION_END.search(t))


def _opens_summary_section(paragraph: Paragraph) -> bool:
    """True when this paragraph opens the summary block (heading styles or a plain title line)."""
    if paragraph_is_headingish(paragraph) and _starts_summary_section(paragraph):
        return True
    t = normalize_section_line(paragraph.text or "")
    if not t or len(t) > 56 or len(t.split()) > 8:
        return False
    return bool(_SUMMARY_TITLE_LINE.match(t))


@dataclass
class SummaryParagraphTarget:
    paragraph: Paragraph
    plain_text: str


@dataclass
class DocxSummaryMap:
    paragraphs: List[SummaryParagraphTarget]

    def plain_texts(self) -> List[str]:
        return [p.plain_text for p in self.paragraphs]


def find_summary_paragraphs(document: Document) -> DocxSummaryMap:
    """
    Body paragraphs under a Summary / Profile / Objective-style header until the next major section.
    """
    paragraphs: List[Paragraph] = list(iter_document_paragraphs(document))
    in_summary = False
    targets: List[SummaryParagraphTarget] = []

    for p in paragraphs:
        if not in_summary:
            if _opens_summary_section(p):
                in_summary = True
            continue

        if _ends_summary_section(p):
            in_summary = False
            continue

        raw = (p.text or "").strip()
        if not raw:
            continue
        if paragraph_is_headingish(p):
            continue
        targets.append(SummaryParagraphTarget(paragraph=p, plain_text=raw))

    return DocxSummaryMap(paragraphs=targets)
