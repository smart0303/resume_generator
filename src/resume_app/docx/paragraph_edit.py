from __future__ import annotations

import re
from copy import deepcopy
from typing import Optional

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

_XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

# XML 1.0 disallows most C0 controls in character data (Word may reject the file).
_ILLEGAL_XML_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_word_paragraph_text(text: str) -> str:
    return _ILLEGAL_XML_TEXT.sub("", text or "")


def paragraph_has_numbering(paragraph: Paragraph) -> bool:
    p = paragraph._element
    pPr = p.find(qn("w:pPr"))
    if pPr is None:
        return False
    return pPr.find(qn("w:numPr")) is not None


def _strip_bullet_prefix(text: str) -> str:
    t = text.lstrip()
    for prefix in ("\u2022", "\u2023", "\u25e6", "\u2043", "-", "*", "•", "◦", "▪"):
        if t.startswith(prefix):
            t = t[len(prefix) :].lstrip()
            break
    return t


def looks_like_manual_bullet(paragraph: Paragraph) -> bool:
    if paragraph_has_numbering(paragraph):
        return True
    style = paragraph.style and paragraph.style.name
    if style and "list bullet" in style.lower():
        return True
    raw = (paragraph.text or "").lstrip()
    if not raw:
        return False
    if raw[:1] in ("-", "*", "•"):
        return True
    if raw.startswith(("\u2022", "\u2023")):
        return True
    return False


def bullet_plain_text(paragraph: Paragraph) -> str:
    """Text used for LLM (manual bullet char stripped)."""
    t = (paragraph.text or "").strip()
    return _strip_bullet_prefix(t).strip()


def outer_bullet_prefix(paragraph: Paragraph) -> str:
    """
    Characters before the semantic bullet text for manually typed bullets.
    For Word list numbering, returns empty string (glyph is not part of runs).
    """
    raw = paragraph.text or ""
    if paragraph_has_numbering(paragraph):
        return ""
    m = re.match(r"^(\s*)([\u2022\u2023\u25e6\u2043\-*•◦▪]+)(\s*)", raw)
    if m:
        return m.group(1) + m.group(2) + m.group(3)
    return ""


def replace_paragraph_text_preserve_run_style(paragraph: Paragraph, new_text: str) -> None:
    """
    Replace all runs with a single run whose rPr clones the first original run.
    Preserves paragraph properties (numPr, spacing, alignment, tabs, styles).
    """
    p = paragraph._element
    r_elems = p.findall(qn("w:r"))
    r_pr_copy: Optional[OxmlElement] = None
    if r_elems:
        first_r = r_elems[0]
        existing = first_r.find(qn("w:rPr"))
        if existing is not None:
            r_pr_copy = deepcopy(existing)
    for r in list(r_elems):
        p.remove(r)
    new_r = OxmlElement("w:r")
    if r_pr_copy is not None:
        new_r.append(r_pr_copy)
    safe = sanitize_word_paragraph_text(new_text)
    t_el = OxmlElement("w:t")
    if safe.startswith(" ") or safe.endswith(" "):
        t_el.set(_XML_SPACE, "preserve")
    t_el.text = safe
    new_r.append(t_el)
    p.append(new_r)
