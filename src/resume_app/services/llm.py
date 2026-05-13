"""OpenAI-powered rewriting with strict JSON contracts."""

from __future__ import annotations

import json
import re
import time
from typing import Any, List, Optional

from openai import OpenAI, OpenAIError

from resume_app.config import Settings, get_settings

_RETRY_AFTER_RE = re.compile(r"try again in ([0-9]+(?:\.[0-9]+)?)\s*s", re.I)


def _groq_transient_rate_limit(exc: BaseException, settings: Settings) -> bool:
    if not settings.uses_groq_api():
        return False
    code = getattr(exc, "status_code", None)
    if code == 429:
        return True
    text = str(exc).lower()
    return "rate_limit" in text or "tokens per minute" in text


def _rate_limit_sleep_seconds(exc: BaseException, attempt_index: int) -> float:
    m = _RETRY_AFTER_RE.search(str(exc))
    if m:
        return min(float(m.group(1)) + 0.5, 120.0)
    return min(2.0**attempt_index, 30.0)


def _completion_tokens_exhausted_json(exc: BaseException) -> bool:
    t = str(exc).lower()
    return (
        "json_validate_failed" in t
        or "max completion tokens reached" in t
        or "failed to generate json" in t
        or "failed_generation" in t
    )


def _json_retry_max_tokens_cap(settings: Settings) -> int:
    """Upper bound for max_tokens when retrying after truncated JSON."""
    if settings.uses_groq_api():
        return min(settings.openai_max_tokens, settings.groq_max_output_retry_ceiling)
    return settings.openai_max_tokens


def _bump_max_tokens_for_json_retry(settings: Settings, current: int) -> int:
    cap = _json_retry_max_tokens_cap(settings)
    bumped = min(cap, max(current + 512, int(current * 1.75)))
    return max(current + 1, bumped)


def _chat_completions_create(settings: Settings, **kwargs: Any):
    """
    Wrap chat.completions.create:
    - Groq: retry 429 after suggested delay.
    - Groq / OpenAI: on JSON truncated by max_tokens, retry with a higher max_tokens cap.
    """
    kw = dict(kwargs)
    max_rate = 5 if settings.uses_groq_api() else 1
    max_json_bumps = 4 if settings.uses_groq_api() else 3
    json_bumps = 0
    while True:
        last_exc: Optional[OpenAIError] = None
        for rate in range(max_rate):
            try:
                return _client().chat.completions.create(**kw)
            except OpenAIError as e:
                last_exc = e
                if rate + 1 < max_rate and _groq_transient_rate_limit(e, settings):
                    time.sleep(_rate_limit_sleep_seconds(e, rate))
                    continue
                break
        assert last_exc is not None
        e = last_exc
        if _groq_transient_rate_limit(e, settings):
            raise _llm_runtime_error(e) from e
        if json_bumps < max_json_bumps and _completion_tokens_exhausted_json(e):
            mt = int(kw.get("max_tokens") or 512)
            new_mt = _bump_max_tokens_for_json_retry(settings, mt)
            if new_mt > mt:
                json_bumps += 1
                kw["max_tokens"] = new_mt
                continue
        raise _llm_runtime_error(e) from e


def _completion_options(settings: Settings, temperature: float) -> dict[str, Any]:
    max_tok = settings.openai_max_tokens
    if settings.uses_groq_api():
        max_tok = min(max_tok, settings.groq_max_output_tokens)
    opts: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tok,
    }
    if settings.openai_use_json_object:
        opts["response_format"] = {"type": "json_object"}
    return opts


def _single_call_max_tokens(settings: Settings) -> int:
    """Larger completion budget for one-shot summary + bullets + skills JSON."""
    cap = min(settings.openai_max_tokens, 16_384)
    if settings.uses_groq_api():
        # Groq TPM includes prompt + max_tokens reservation; never force a multi-k floor.
        return min(cap, max(768, settings.groq_max_output_tokens * 2))
    return cap


def _completion_options_single(settings: Settings, temperature: float) -> dict[str, Any]:
    opts = _completion_options(settings, temperature)
    opts = dict(opts)
    opts["max_tokens"] = _single_call_max_tokens(settings)
    return opts


SYSTEM_TAILOR = """You are an expert resume editor and ATS-aware writer.
You rewrite resume experience bullet points to align with a job description.

Rules:
- Preserve factual accuracy: do not invent employers, dates, titles, metrics, tools, or outcomes not supported by the original bullets or resume context.
- You may clarify phrasing, strengthen impact, and mirror relevant terminology from the job description when it honestly reflects the candidate's work.
- Keep each bullet roughly similar length unless shortening improves clarity.
- Use strong action verbs and quantified outcomes only when present in the source or clearly implied.
- Return ONLY valid JSON matching the requested schema. No markdown fences."""

SYSTEM_SUMMARY = """You are an expert resume editor and ATS-aware writer.
You rewrite resume summary, profile, objective, or overview paragraphs to **target the provided job description**.

Rules:
- Use the job description as the primary guide: reflect the role title (or close equivalent), seniority, domain, and core responsibilities **when they match** what the resume context actually supports.
- Preserve factual accuracy: do not invent employers, titles, credentials, metrics, or skills not supported by the original paragraphs or resume context.
- Keep the same number of paragraphs as the input: output list length must match input list length (one output string per input string, same order).
- Tighten phrasing for clarity; naturally weave in job-relevant keywords, tools, and terminology from the job description where they honestly describe the candidate (ATS-friendly, not keyword stuffing).
- Aim for similar length per paragraph unless shortening improves clarity.
- Return ONLY valid JSON matching the requested schema. No markdown fences."""

SYSTEM_SKILLS = """You are an expert resume editor and ATS-aware writer.
You update resume skills / technologies content for a job description.

Rules:
- Preserve factual accuracy: do not claim tools, languages, frameworks, or domains the candidate has not plausibly used (infer only from the provided skills lines and resume context).
- When adding keywords, add only **technical** (hard) skills: languages, frameworks, libraries, databases, cloud platforms, DevOps/tooling, software, protocols, and similar concrete stack items. Do **not** add soft skills or generic traits (e.g. leadership, communication, teamwork, problem-solving, work ethic) or other non-technical competencies.
- Add **missing** job-relevant **technical** terms when they clearly fit the candidate's background (e.g. already implied by experience or adjacent skills).
- Keep the same number of items as the input: output list length must match input list length (one output string per input string, same order). Merge technical additions into each line naturally (comma lists, short phrases, or single-skill bullets as appropriate). Leave existing non-technical wording on a line unchanged unless you must rephrase for clarity.
- Return ONLY valid JSON matching the requested schema. No markdown fences."""

SYSTEM_RESUME_EXTRACT = """You extract structured content from plain resume text for downstream editing.
Return ONLY valid JSON. No markdown fences.

Rules:
- summary_paragraphs: strings in top-to-bottom order for the Summary / Professional Summary / Profile / Objective / Overview / Highlights section body only (not section headers). If there is no such section, use [].
- experience_bullets: strings in top-to-bottom order for bullet points that describe work experience, responsibilities, or achievements only (not education, not skills-only lists unless clearly part of experience). If none, use [].
- skills_paragraphs: strings in top-to-bottom order for the Skills / Technical Skills / Technologies / Core competencies section body (each bullet line or paragraph chunk under that header, not the header). If none, use []."""

SYSTEM_SINGLE_DOCX_TAILOR = """You rewrite resume summary/profile paragraphs, experience bullets, and skills lines for a job description in a single response.
Return ONLY valid JSON. No markdown fences.

Rules:
- Preserve factual accuracy; do not invent employers, titles, metrics, or skills not supported by the inputs or resume context.
- summary_paragraphs_out must have the SAME length as summary_paragraphs_in (same order). If summary_paragraphs_in is empty, summary_paragraphs_out must be [].
- bullets_out must have the SAME length as bullets_in (same order). If bullets_in is empty, bullets_out must be [].
- skills_paragraphs_out must have the SAME length as skills_paragraphs_in (same order). If skills_paragraphs_in is empty, skills_paragraphs_out must be [].
- For skills: add missing **technical** stack keywords only when honestly supported by the resume context; do not add soft skills or generic traits; keep one output string per input string.
- For summary: rewrite each paragraph so it clearly speaks to the job description (role, scope, priorities) while staying truthful to the resume context; same count and order as summary_paragraphs_in.
- Align experience bullet wording with the job description where it reflects the candidate's real background; keep bullets concise and ATS-friendly."""

SYSTEM_SINGLE_PDF_TAILOR = """You read plain resume text and a job description. Identify (1) summary/profile/overview-style paragraphs, (2) work experience bullet points, and (3) skills/technologies (stack-style) lines, then rewrite ALL three sets to align with the job description.
Return ONLY valid JSON. No markdown fences.

Rules:
- Preserve factual accuracy; do not invent employers, titles, metrics, or skills not supported by the resume text.
- summary_paragraphs_out: tailored summary/profile paragraphs in reading order (use [] if none), explicitly aligned to the job description (role, domain, must-haves) while staying factual to the resume.
- bullets_out: tailored experience bullets in reading order (use [] if none).
- skills_paragraphs_out: tailored skills lines in reading order (use [] if none). Add missing **technical** skills only when they fit the candidate's stated background; do not add soft skills or generic competencies there.
- Do not include section headers in the arrays—only body text and bullet lines."""


def _client() -> OpenAI:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    kwargs: dict[str, str] = {"api_key": settings.openai_api_key}
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    return OpenAI(**kwargs)


def _llm_runtime_error(exc: OpenAIError) -> RuntimeError:
    """Wrap SDK errors with actionable hints for common billing issues."""
    text = str(exc).lower()
    msg = f"OpenAI API error: {exc}"
    if "insufficient_quota" in text:
        msg += (
            " OpenAI's API is not included in the free ChatGPT plan; `insufficient_quota` means "
            "there are no API credits on this key. Add billing/credits at "
            "https://platform.openai.com/account/billing , or use Groq's free tier with this app "
            "(set OPENAI_BASE_URL + OPENAI_MODEL in .env — see README)."
        )
    elif "json_validate_failed" in text or "max completion tokens reached" in text:
        msg += (
            " The model hit the output token limit before finishing valid JSON (common with JSON mode). "
            "The app retries with a higher max_tokens automatically; if this still appears, on Groq raise "
            "GROQ_MAX_OUTPUT_TOKENS and/or GROQ_MAX_OUTPUT_RETRY_CEILING, lower GROQ_REWRITE_BATCH_SIZE, "
            "keep GROQ_EXPERIENCE_BATCHED=true, or set OPENAI_USE_JSON_OBJECT=false. "
            "On OpenAI, raise OPENAI_MAX_TOKENS."
        )
    elif "rate_limit" in text or "413" in text or "tokens per minute" in text:
        msg += (
            " Groq rejected the request because prompt+output exceeded your tier's token-per-minute budget. "
            "This app batches, trims prompts, and retries 429s for Groq; lower GROQ_MAX_OUTPUT_TOKENS / "
            "GROQ_MAX_RESUME_CHARS / GROQ_MAX_JD_CHARS, keep GROQ_ALLOW_PARALLEL_SECTION_REWRITES=false, "
            "or shorten the pasted job description. Upgrade tier at Groq billing if you need higher TPM."
        )
    return RuntimeError(msg)


def _rewrite_one_chunk(
    chunk_bullets: List[str],
    resume_excerpt: str,
    jd_excerpt: str,
    settings: Settings,
    *,
    use_boosted_output_cap: bool = False,
) -> List[str]:
    """Single chat completion: rewrite ``chunk_bullets`` in order."""
    if not chunk_bullets:
        return []
    n = len(chunk_bullets)
    payload = {
        "bullets_in": chunk_bullets,
        "resume_context": resume_excerpt,
        "job_description": jd_excerpt,
    }
    schema_hint = (
        '{"bullets_out": ["string", ...] } '
        f"where bullets_out has exactly {n} items, same order as bullets_in."
    )
    user = (
        "Rewrite the experience bullets for alignment with the job description.\n"
        f"JSON shape: {schema_hint}\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    messages = [
        {"role": "system", "content": SYSTEM_TAILOR},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            try:
                temp = 0.35 if attempt == 0 else 0.15
                comp_opts = (
                    _completion_options_single(settings, temp)
                    if use_boosted_output_cap
                    else _completion_options(settings, temp)
                )
                resp = _chat_completions_create(
                    settings,
                    model=settings.openai_model,
                    messages=messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": "Your previous reply was invalid. Return bullets_out with the EXACT same count as bullets_in.",
                        }
                    ],
                    **comp_opts,
                )
            except OpenAIError as e:
                raise _llm_runtime_error(e) from e
            raw = resp.choices[0].message.content or "{}"
            data: Any = json.loads(raw)
            out = data.get("bullets_out")
            if not isinstance(out, list):
                raise ValueError("bullets_out not a list")
            out_strs = [str(x).strip() for x in out]
            if len(out_strs) != n:
                raise ValueError("bullets_out length mismatch")
            return out_strs
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_err = e
            continue
    assert last_err is not None
    return [b for b in chunk_bullets]


def rewrite_experience_bullets(
    bullets: List[str],
    resume_context: str,
    job_description: str,
) -> List[str]:
    """Rewrite bullets in order; output length must match input length."""
    if not bullets:
        return []
    settings = get_settings()

    if settings.uses_groq_api():
        rc = resume_context[: settings.groq_max_resume_chars]
        jd = job_description[: settings.groq_max_jd_chars]
        if not settings.groq_experience_batched:
            return _rewrite_one_chunk(
                bullets,
                rc,
                jd,
                settings,
                use_boosted_output_cap=True,
            )
        out: List[str] = []
        step = settings.groq_rewrite_batch_size
        for i in range(0, len(bullets), step):
            chunk = bullets[i : i + step]
            out.extend(_rewrite_one_chunk(chunk, rc, jd, settings))
        return out

    n = len(bullets)
    ctx_cap = 24000 if n <= 12 else 12000 if n <= 24 else 8000
    jd_cap = 24000 if n <= 12 else 12000 if n <= 24 else 8000
    return _rewrite_one_chunk(
        bullets,
        resume_context[:ctx_cap],
        job_description[:jd_cap],
        settings,
    )


def _rewrite_summary_chunk(
    chunk_paragraphs: List[str],
    resume_excerpt: str,
    jd_excerpt: str,
    settings: Settings,
) -> List[str]:
    """Single chat completion: rewrite summary paragraphs in order (same count)."""
    if not chunk_paragraphs:
        return []
    n = len(chunk_paragraphs)
    payload = {
        "summary_paragraphs_in": chunk_paragraphs,
        "resume_context": resume_excerpt,
        "job_description": jd_excerpt,
    }
    schema_hint = (
        '{"summary_paragraphs_out": ["string", ...] } '
        f"where summary_paragraphs_out has exactly {n} items, same order as summary_paragraphs_in."
    )
    user = (
        "Rewrite the summary/profile paragraphs so they directly address the job description "
        "(target role, responsibilities, and relevant keywords) using only facts supported by "
        "the resume context.\n"
        f"JSON shape: {schema_hint}\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    messages = [
        {"role": "system", "content": SYSTEM_SUMMARY},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            try:
                resp = _chat_completions_create(
                    settings,
                    model=settings.openai_model,
                    messages=messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": "Your previous reply was invalid. Return summary_paragraphs_out with the EXACT same count as summary_paragraphs_in.",
                        }
                    ],
                    **_completion_options(settings, 0.35 if attempt == 0 else 0.15),
                )
            except OpenAIError as e:
                raise _llm_runtime_error(e) from e
            raw = resp.choices[0].message.content or "{}"
            data: Any = json.loads(raw)
            out = data.get("summary_paragraphs_out")
            if not isinstance(out, list):
                raise ValueError("summary_paragraphs_out not a list")
            out_strs = [str(x).strip() for x in out]
            if len(out_strs) != n:
                raise ValueError("summary_paragraphs_out length mismatch")
            return out_strs
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_err = e
            continue
    assert last_err is not None
    return [p for p in chunk_paragraphs]


def rewrite_summary_paragraphs(
    paragraphs: List[str],
    resume_context: str,
    job_description: str,
) -> List[str]:
    """Rewrite summary/profile paragraphs in order; output length matches input."""
    if not paragraphs:
        return []
    settings = get_settings()
    if settings.uses_groq_api():
        rc = resume_context[: settings.groq_max_resume_chars]
        jd = job_description[: settings.groq_max_jd_chars]
        out: List[str] = []
        step = max(1, min(settings.groq_rewrite_batch_size, 6))
        for i in range(0, len(paragraphs), step):
            chunk = paragraphs[i : i + step]
            out.extend(_rewrite_summary_chunk(chunk, rc, jd, settings))
        return out

    return _rewrite_summary_chunk(
        paragraphs,
        resume_context[:24000],
        job_description[:24000],
        settings,
    )


def _rewrite_skills_chunk(
    chunk_paragraphs: List[str],
    resume_excerpt: str,
    jd_excerpt: str,
    settings: Settings,
) -> List[str]:
    if not chunk_paragraphs:
        return []
    n = len(chunk_paragraphs)
    payload = {
        "skills_paragraphs_in": chunk_paragraphs,
        "resume_context": resume_excerpt,
        "job_description": jd_excerpt,
    }
    schema_hint = (
        '{"skills_paragraphs_out": ["string", ...] } '
        f"where skills_paragraphs_out has exactly {n} items, same order as skills_paragraphs_in."
    )
    user = (
        "Update skills/technologies lines for the job description: add missing **technical** "
        "keywords (stack/tools/languages/platforms) when honestly supported by the resume context; "
        "do not add soft skills or generic traits; keep one output string per input line.\n"
        f"JSON shape: {schema_hint}\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    messages = [
        {"role": "system", "content": SYSTEM_SKILLS},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            try:
                resp = _chat_completions_create(
                    settings,
                    model=settings.openai_model,
                    messages=messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": "Your previous reply was invalid. Return skills_paragraphs_out with the EXACT same count as skills_paragraphs_in.",
                        }
                    ],
                    **_completion_options(settings, 0.35 if attempt == 0 else 0.15),
                )
            except OpenAIError as e:
                raise _llm_runtime_error(e) from e
            raw = resp.choices[0].message.content or "{}"
            data: Any = json.loads(raw)
            out = data.get("skills_paragraphs_out")
            if not isinstance(out, list):
                raise ValueError("skills_paragraphs_out not a list")
            out_strs = [str(x).strip() for x in out]
            if len(out_strs) != n:
                raise ValueError("skills_paragraphs_out length mismatch")
            return out_strs
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_err = e
            continue
    assert last_err is not None
    return [p for p in chunk_paragraphs]


def rewrite_skills_paragraphs(
    paragraphs: List[str],
    resume_context: str,
    job_description: str,
) -> List[str]:
    """Update skills lines in order; output length matches input."""
    if not paragraphs:
        return []
    settings = get_settings()
    if settings.uses_groq_api():
        rc = resume_context[: settings.groq_max_resume_chars]
        jd = job_description[: settings.groq_max_jd_chars]
        out: List[str] = []
        step = max(1, min(settings.groq_rewrite_batch_size, 6))
        for i in range(0, len(paragraphs), step):
            chunk = paragraphs[i : i + step]
            out.extend(_rewrite_skills_chunk(chunk, rc, jd, settings))
        return out

    return _rewrite_skills_chunk(
        paragraphs,
        resume_context[:24000],
        job_description[:24000],
        settings,
    )


def extract_resume_sections_from_resume_text(resume_text: str) -> tuple[List[str], List[str], List[str]]:
    """
    From plain resume text (e.g. PDF), extract summary, experience bullets, and skills lines.
    Returns (summary_paragraphs, experience_bullets, skills_paragraphs).
    """
    settings = get_settings()
    cap = settings.groq_extract_resume_chars if settings.uses_groq_api() else 32000
    user = (
        'Return JSON with keys "summary_paragraphs", "experience_bullets", and "skills_paragraphs" '
        "(arrays of strings). See system rules for definitions.\n\nRESUME_TEXT:\n"
        + resume_text[:cap]
    )
    try:
        resp = _chat_completions_create(
            settings,
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": SYSTEM_RESUME_EXTRACT},
                {"role": "user", "content": user},
            ],
            **_completion_options(settings, 0.1),
        )
    except OpenAIError as e:
        raise _llm_runtime_error(e) from e
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [], [], []
    if not isinstance(data, dict):
        return [], [], []
    summary = data.get("summary_paragraphs")
    bullets = data.get("experience_bullets")
    skills = data.get("skills_paragraphs")
    s_clean: List[str] = []
    if isinstance(summary, list):
        s_clean = [str(x).strip() for x in summary if str(x).strip()]
    b_clean: List[str] = []
    if isinstance(bullets, list):
        b_clean = [str(x).strip() for x in bullets if str(x).strip()]
    k_clean: List[str] = []
    if isinstance(skills, list):
        k_clean = [str(x).strip() for x in skills if str(x).strip()]
    return s_clean, b_clean, k_clean


def rewrite_docx_sections_single_call(
    summary_in: List[str],
    bullets_in: List[str],
    skills_in: List[str],
    resume_context: str,
    job_description: str,
) -> tuple[List[str], List[str], List[str]]:
    """One LLM call: tailored summary + experience + skills (same lengths as inputs)."""
    if not summary_in and not bullets_in and not skills_in:
        return [], [], []
    settings = get_settings()
    ns, nb, nk = len(summary_in), len(bullets_in), len(skills_in)
    if settings.uses_groq_api():
        rc = resume_context[: settings.groq_max_resume_chars]
        jd = job_description[: settings.groq_max_jd_chars]
    else:
        rc = resume_context[:24000]
        jd = job_description[:24000]
    payload = {
        "summary_paragraphs_in": summary_in,
        "bullets_in": bullets_in,
        "skills_paragraphs_in": skills_in,
        "resume_context": rc,
        "job_description": jd,
    }
    hint = (
        '{"summary_paragraphs_out": [...], "bullets_out": [...], "skills_paragraphs_out": [...] } '
        f"with lens ({ns}, {nb}, {nk}) matching inputs in order."
    )
    user = (
        "Rewrite all items for the job description: prioritize tailoring the summary to the role, "
        "then experience bullets, then technical skills lines.\n"
        + hint
        + "\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    messages = [
        {"role": "system", "content": SYSTEM_SINGLE_DOCX_TAILOR},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            try:
                resp = _chat_completions_create(
                    settings,
                    model=settings.openai_model,
                    messages=messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": "Invalid JSON or wrong array lengths. Match summary_paragraphs_out, bullets_out, and skills_paragraphs_out lengths to inputs exactly.",
                        }
                    ],
                    **_completion_options_single(settings, 0.3 if attempt == 0 else 0.15),
                )
            except OpenAIError as e:
                raise _llm_runtime_error(e) from e
            raw = resp.choices[0].message.content or "{}"
            data: Any = json.loads(raw)
            sout = data.get("summary_paragraphs_out")
            bout = data.get("bullets_out")
            kout = data.get("skills_paragraphs_out")
            if not isinstance(sout, list) or not isinstance(bout, list) or not isinstance(kout, list):
                raise ValueError("missing out lists")
            s_strs = [str(x).strip() for x in sout]
            b_strs = [str(x).strip() for x in bout]
            k_strs = [str(x).strip() for x in kout]
            if len(s_strs) != ns or len(b_strs) != nb or len(k_strs) != nk:
                raise ValueError("length mismatch single call")
            return s_strs, b_strs, k_strs
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_err = e
            continue
    assert last_err is not None
    return [p for p in summary_in], [b for b in bullets_in], [k for k in skills_in]


def tailor_pdf_sections_single_call(resume_text: str, job_description: str) -> tuple[List[str], List[str], List[str]]:
    """One LLM call: tailored summary, experience bullets, and skills lines from raw resume + JD."""
    settings = get_settings()
    cap = settings.groq_extract_resume_chars if settings.uses_groq_api() else 32000
    jd_cap = settings.groq_max_jd_chars if settings.uses_groq_api() else 24000
    user = (
        "JOB_DESCRIPTION:\n"
        + job_description[:jd_cap]
        + "\n\nRESUME_TEXT:\n"
        + resume_text[:cap]
    )
    messages = [
        {"role": "system", "content": SYSTEM_SINGLE_PDF_TAILOR},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        try:
            try:
                resp = _chat_completions_create(
                    settings,
                    model=settings.openai_model,
                    messages=messages
                    if attempt == 0
                    else messages
                    + [
                        {
                            "role": "user",
                            "content": "Return valid JSON with summary_paragraphs_out, bullets_out, and skills_paragraphs_out arrays.",
                        }
                    ],
                    **_completion_options_single(settings, 0.25 if attempt == 0 else 0.12),
                )
            except OpenAIError as e:
                raise _llm_runtime_error(e) from e
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("not dict")
            sout = data.get("summary_paragraphs_out")
            bout = data.get("bullets_out")
            kout = data.get("skills_paragraphs_out")
            if not isinstance(sout, list) or not isinstance(bout, list) or not isinstance(kout, list):
                raise ValueError("bad lists")
            s_clean = [str(x).strip() for x in sout if str(x).strip()]
            b_clean = [str(x).strip() for x in bout if str(x).strip()]
            k_clean = [str(x).strip() for x in kout if str(x).strip()]
            return s_clean, b_clean, k_clean
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            last_err = e
            continue
    return [], [], []


def extract_experience_bullets_from_resume_text(resume_text: str) -> List[str]:
    """Backward-compatible: experience bullets only (uses combined extraction)."""
    _, bullets, _ = extract_resume_sections_from_resume_text(resume_text)
    return bullets
