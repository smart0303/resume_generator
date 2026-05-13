from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple

from docx import Document
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.shared import Pt

from resume_app.config import get_settings
from resume_app.docx.blocks import iter_document_paragraphs
from resume_app.docx.experience_section import find_experience_bullets
from resume_app.docx.paragraph_edit import (
    outer_bullet_prefix,
    replace_paragraph_text_preserve_run_style,
    sanitize_word_paragraph_text,
)
from resume_app.docx.skills_section import find_skills_paragraphs
from resume_app.docx.summary_section import find_summary_paragraphs
from resume_app.models import SourceFormat
from resume_app.parsers.pdf_text import extract_pdf_text
from resume_app.services import llm as llm_service


def _rewrite_summary_experience_skills_texts(
    summary_plain: list[str],
    bullet_plain: list[str],
    skills_plain: list[str],
    resume_context: str,
    job_description: str,
) -> tuple[list[str], list[str], list[str]]:
    """
    Run summary and experience LLM rewrites. Skills lines are returned unchanged (third tuple
    element is always a copy of ``skills_plain``). Uses a thread pool when multiple pipelines
    are active, ``llm_parallel_summary_experience`` is enabled, and either the provider is not
    Groq or ``groq_allow_parallel_section_rewrites`` is true.
    """
    has_s, has_b, has_k = bool(summary_plain), bool(bullet_plain), bool(skills_plain)
    if not has_s and not has_b and not has_k:
        return [], [], []

    skills_unchanged = list(skills_plain)
    settings = get_settings()

    def run_sequential() -> tuple[list[str], list[str], list[str]]:
        s = llm_service.rewrite_summary_paragraphs(summary_plain, resume_context, job_description) if has_s else []
        b = llm_service.rewrite_experience_bullets(bullet_plain, resume_context, job_description) if has_b else []
        return s, b, skills_unchanged

    if not settings.llm_parallel_summary_experience:
        return run_sequential()
    if settings.uses_groq_api() and not settings.groq_allow_parallel_section_rewrites:
        return run_sequential()

    jobs: list[tuple[str, object]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        if has_s:
            jobs.append(
                (
                    "s",
                    pool.submit(
                        llm_service.rewrite_summary_paragraphs,
                        summary_plain,
                        resume_context,
                        job_description,
                    ),
                )
            )
        if has_b:
            jobs.append(
                (
                    "b",
                    pool.submit(
                        llm_service.rewrite_experience_bullets,
                        bullet_plain,
                        resume_context,
                        job_description,
                    ),
                )
            )
        out: dict[str, list[str]] = {"s": [], "b": []}
        for key, fut in jobs:
            out[key] = fut.result()
        return out["s"], out["b"], skills_unchanged


def _full_docx_context(document: Document) -> str:
    return "\n".join(
        (p.text or "").strip() for p in iter_document_paragraphs(document) if (p.text or "").strip()
    )


def _add_heading_safe(doc: Document, text: str) -> None:
    for style_name in ("Heading 2", "Heading 1", "Title"):
        try:
            doc.add_paragraph(text, style=style_name)
            return
        except (KeyError, ValueError):
            continue
    doc.add_paragraph(text)


def _add_list_item_safe(doc: Document, text: str) -> None:
    safe = sanitize_word_paragraph_text(text)
    for style_name in ("List Bullet", "List Paragraph", "Normal"):
        try:
            p = doc.add_paragraph(style=style_name)
            p.add_run(safe)
            return
        except (KeyError, ValueError):
            continue
    p = doc.add_paragraph()
    p.add_run(sanitize_word_paragraph_text("• " + text))


def tailor_docx_in_place(docx_bytes: bytes, job_description: str) -> Tuple[bytes, int, int, int, Optional[str]]:
    """
    Rewrites summary and experience bullets in-place where detected. The skills section is
    never modified. Returns (output_bytes, bullet_count, summary_count, skills_rewritten_count, note).
    ``skills_rewritten_count`` is always 0.
    """
    stream = io.BytesIO(docx_bytes)
    try:
        document = Document(stream)
    except Exception as e:
        raise ValueError("Could not read DOCX (file may be corrupt or not a Word document).") from e

    summary_map = find_summary_paragraphs(document)
    exp_map = find_experience_bullets(document)
    skills_map = find_skills_paragraphs(document)
    if not summary_map.paragraphs and not exp_map.bullets and not skills_map.paragraphs:
        note = (
            "No summary, experience bullets, or skills body lines were detected. "
            "Use headings such as 'Professional Summary', 'Experience', or 'Skills'."
        )
        return docx_bytes, 0, 0, 0, note

    resume_context = _full_docx_context(document)
    settings = get_settings()
    skills_orig = skills_map.plain_texts()

    if settings.llm_single_call_tailor:
        s_new, rewritten, _ = llm_service.rewrite_docx_sections_single_call(
            summary_map.plain_texts(),
            exp_map.plain_texts(),
            [],
            resume_context,
            job_description,
        )
    else:
        s_new, rewritten, _ = _rewrite_summary_experience_skills_texts(
            summary_map.plain_texts(),
            exp_map.plain_texts(),
            skills_orig,
            resume_context,
            job_description,
        )

    summary_n = 0
    if summary_map.paragraphs:
        for tgt, new in zip(summary_map.paragraphs, s_new):
            replace_paragraph_text_preserve_run_style(tgt.paragraph, new)
        summary_n = len(summary_map.paragraphs)

    bullet_n = 0
    if exp_map.bullets:
        for target, new_body in zip(exp_map.bullets, rewritten):
            prefix = outer_bullet_prefix(target.paragraph)
            replace_paragraph_text_preserve_run_style(target.paragraph, prefix + new_body)
        bullet_n = len(exp_map.bullets)

    skills_n = 0

    note: Optional[str] = None
    parts: list[str] = []
    if not summary_map.paragraphs:
        parts.append("No summary section detected.")
    if not exp_map.bullets:
        parts.append("No experience bullets detected.")
    if not skills_map.paragraphs:
        parts.append("No skills section detected.")
    if parts and (summary_n or bullet_n or skills_map.paragraphs):
        note = " ".join(parts)

    out = io.BytesIO()
    document.save(out)
    return out.getvalue(), bullet_n, summary_n, skills_n, note


def _build_pdf_sourced_docx(
    original_text: str,
    tailored_summary: list[str],
    tailored_bullets: list[str],
    tailored_skills: list[str],
) -> bytes:
    doc = Document()
    note = doc.add_paragraph()
    run = note.add_run(
        "Source: PDF. Original layout and typography cannot be preserved when converting "
        "from PDF to DOCX. The block below is extracted text for reference; tailored "
        "sections follow."
    )
    run.italic = True
    note.paragraph_format.space_after = Pt(8)

    _add_heading_safe(doc, "Resume text (extracted)")
    body = doc.add_paragraph(
        sanitize_word_paragraph_text(original_text[:12000] + ("..." if len(original_text) > 12000 else ""))
    )
    body.paragraph_format.alignment = WD_PARAGRAPH_ALIGNMENT.LEFT

    if tailored_summary:
        _add_heading_safe(doc, "Summary - tailored")
        for s in tailored_summary:
            p = doc.add_paragraph()
            p.add_run(sanitize_word_paragraph_text(s))

    if tailored_skills:
        _add_heading_safe(doc, "Skills - tailored")
        for line in tailored_skills:
            p = doc.add_paragraph()
            p.add_run(sanitize_word_paragraph_text(line))

    if tailored_bullets:
        _add_heading_safe(doc, "Experience - tailored")
        for b in tailored_bullets:
            _add_list_item_safe(doc, b)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def tailor_pdf_to_docx(pdf_bytes: bytes, job_description: str) -> Tuple[bytes, int, int, int, Optional[str]]:
    text = extract_pdf_text(pdf_bytes)
    if not text.strip():
        return _build_pdf_sourced_docx("", [], [], []), 0, 0, 0, "Could not extract text from PDF."

    settings = get_settings()
    summary_raw, bullets_raw, skills_raw = llm_service.extract_resume_sections_from_resume_text(text)
    if not summary_raw and not bullets_raw and not skills_raw:
        note = "No summary, experience bullets, or skills lines could be extracted from the PDF text."
        return _build_pdf_sourced_docx(text, [], [], []), 0, 0, 0, note

    if settings.llm_single_call_tailor:
        if not summary_raw and not bullets_raw:
            return (
                _build_pdf_sourced_docx(text, [], [], skills_raw),
                0,
                0,
                0,
                "Extracted skills only; no summary or experience bullets found for single-call tailoring.",
            )
        tailored_summary, tailored_bullets, _ = llm_service.rewrite_docx_sections_single_call(
            summary_raw,
            bullets_raw,
            [],
            text,
            job_description,
        )
        tailored_skills = list(skills_raw)
    else:
        tailored_summary, tailored_bullets, tailored_skills = _rewrite_summary_experience_skills_texts(
            summary_raw,
            bullets_raw,
            skills_raw,
            text,
            job_description,
        )

    out = _build_pdf_sourced_docx(text, tailored_summary, tailored_bullets, tailored_skills)
    note = (
        "PDF source: output DOCX uses a clean template; original visual formatting cannot be preserved."
    )
    if settings.llm_single_call_tailor:
        note += " Single-call mode: extract plus summary/experience only (skills unchanged)."
    return out, len(tailored_bullets), len(tailored_summary), 0, note


def tailor_resume(
    file_bytes: bytes, filename: str, job_description: str
) -> Tuple[bytes, SourceFormat, int, int, int, Optional[str]]:
    """
    Returns (docx_bytes, format, experience_bullet_count, summary_paragraph_count, skills_rewritten_count, note).
    ``skills_rewritten_count`` is always 0 (skills section is never modified).
    """
    lower = filename.lower()
    if lower.endswith(".docx"):
        out, n_bullets, n_summary, n_skills, note = tailor_docx_in_place(file_bytes, job_description)
        return out, SourceFormat.DOCX, n_bullets, n_summary, n_skills, note
    if lower.endswith(".pdf"):
        out, n_bullets, n_summary, n_skills, note = tailor_pdf_to_docx(file_bytes, job_description)
        return out, SourceFormat.PDF, n_bullets, n_summary, n_skills, note
    raise ValueError("Unsupported file type. Upload .docx or .pdf")
