# Resume tailor

Python service that tailors **summary/profile**, **skills/technologies** lines (when detected), and **experience bullet points** on a resume to a specific **job description** using an **OpenAI-compatible** HTTP API (default setup: **Groq**; optional: **OpenAI**). Users upload a **DOCX** or **PDF** resume and paste a job description in the web dashboard; the app returns a **DOCX** download.

## Features

- **DOCX path:** Detects body text under a **Summary / Profile / Objective**-style header, lines under a **Skills / Technical Skills / Technologies**-style header, and bullets under an **Experience**-style section (including content in tables), rewrites them with the model, and saves a new DOCX while keeping **paragraph layout and list formatting** and cloning **run styling** from the first original run of each edited paragraph.
- **PDF path:** Extracts text with PyMuPDF, uses the model to isolate **summary**, **skills**, and **experience** content, rewrites all three, and builds a **new** DOCX (original PDF layout is not preserved; see [Limitations](#limitations)).
- **Dashboard:** `GET /` serves a small upload form; `POST /api/tailor` returns the tailored file.
- **Prompting:** JSON-shaped responses, factual-accuracy instructions, optional retry; falls back to original bullets, summary, or skills chunks if the model twice returns an invalid payload.

## Requirements

- **Python 3.11+**
- A **Groq** API key (free tier, OpenAI-compatible) **or** **OpenAI** API credits for `api.openai.com`

## Installation

From the repository root:

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\pip install -e .
```

**macOS / Linux:**

```bash
source .venv/bin/activate
pip install -e .
```

Alternatively, install dependencies only:

```bash
pip install -r requirements.txt
```

Then ensure `src` is on `PYTHONPATH` if you do not use editable install, for example:

```bash
set PYTHONPATH=src   # Windows CMD
export PYTHONPATH=src  # Unix
```

## Configuration

Copy `env.example` to `.env` in the project root (or set variables in your environment):

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | For Groq | If set (and `OPENAI_API_KEY` is empty or the same value), the app defaults to Groq’s OpenAI-compatible URL and a Llama chat model. Easiest way to use Groq. |
| `OPENAI_API_KEY` | One of the above | API key for `api.openai.com` **or** for the server at `OPENAI_BASE_URL` (e.g. paste your Groq key here instead of using `GROQ_API_KEY`). |
| `OPENAI_MODEL` | No | Model id on that server. Default: `gpt-4o-mini` (OpenAI only). With `GROQ_API_KEY` shortcut, defaults to `llama-3.1-8b-instant` unless you set this. |
| `OPENAI_BASE_URL` | No | If set, use an **OpenAI-compatible** API (e.g. Groq: `https://api.groq.com/openai/v1`). With `GROQ_API_KEY` alone, this is set automatically. |
| `OPENAI_USE_JSON_OBJECT` | No | Default `true`. Set `false` if your provider rejects `response_format` JSON mode. |
| `OPENAI_MAX_TOKENS` | No | Default `8192`. Increase (e.g. `16384`) if Groq returns `json_validate_failed` / “max completion tokens reached” while using JSON mode. |

`pydantic-settings` loads `.env` automatically when the app runs.

### Using Groq (no OpenAI billing)

1. Create an API key at [Groq Console](https://console.groq.com/).
2. In `.env`, **remove or comment out a leftover `OPENAI_API_KEY` that is still an OpenAI `sk-…` key**, otherwise the app keeps using OpenAI (not Groq).

**Minimal `.env` (recommended):**

```env
GROQ_API_KEY=gsk_your_groq_key_here
```

Optional: override the model Groq serves (see their docs for current ids):

```env
GROQ_API_KEY=gsk_your_groq_key_here
OPENAI_MODEL=llama-3.3-70b-versatile
```

**Equivalent explicit vars** (same client as above):

```env
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=gsk_your_groq_key_here
OPENAI_MODEL=llama-3.1-8b-instant
```

Model ids change over time; pick an active chat model from Groq’s documentation if the default is deprecated.

### Groq “TPM / request too large” (HTTP 413)

Groq’s **free / on-demand** tier enforces a low **tokens-per-minute** budget. Each request counts **prompt + reserved completion** toward TPM; overlapping calls add up, so this app **serializes** summary / experience / skills rewrites on Groq by default and **retries** HTTP **429** after the delay Groq suggests.

This project **auto-detects Groq** (`groq.com` in `OPENAI_BASE_URL` or via `GROQ_API_KEY` shortcut) and:

- **Caps** completion tokens (`GROQ_MAX_OUTPUT_TOKENS`, default **1536**; on truncated JSON the client **retries** with a higher `max_tokens` up to `GROQ_MAX_OUTPUT_RETRY_CEILING`, default **4096**). Single-call DOCX/PDF uses a modest multiple of the base cap, not a multi-thousand floor.
- **By default, splits experience bullets across several Groq requests** (`GROQ_REWRITE_BATCH_SIZE`, default **3**) to stay under low TPM limits; set **`GROQ_EXPERIENCE_BATCHED=false`** to use **one** request for all bullets instead (often spikes TPM).
- **Truncates** resume/job text per call (`GROQ_MAX_RESUME_CHARS` / `GROQ_MAX_JD_CHARS`).

If you still hit **TPM / 429**, lower char caps or batch size; if you hit **`json_validate_failed`**, the app retries with a higher output cap—raise **`GROQ_MAX_OUTPUT_RETRY_CEILING`** or **`OPENAI_MAX_TOKENS`** if truncation persists on very long resumes.

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_REWRITE_BATCH_SIZE` | `3` | Bullets per request when `GROQ_EXPERIENCE_BATCHED=true`. Ignored when batched mode is off. |
| `GROQ_EXPERIENCE_BATCHED` | `true` | If `false`, send **all** experience bullets in **one** Groq request (no splitting by bullet count). |
| `GROQ_MAX_RESUME_CHARS` | `3000` | Resume excerpt (chars) per Groq rewrite call. |
| `GROQ_MAX_JD_CHARS` | `3000` | Job description excerpt (chars) per Groq rewrite call. |
| `GROQ_MAX_OUTPUT_TOKENS` | `1536` | Initial max completion tokens per Groq call. |
| `GROQ_MAX_OUTPUT_RETRY_CEILING` | `4096` | After `json_validate_failed`, retries may raise `max_tokens` up to this (still ≤ `OPENAI_MAX_TOKENS`). |
| `GROQ_EXTRACT_RESUME_CHARS` | `8000` | Max resume text (chars) for PDF section extraction on Groq. |
| `GROQ_ALLOW_PARALLEL_SECTION_REWRITES` | `false` | If `true` on Groq, summary/experience/skills rewrites may run **in parallel** (faster, easy to trip TPM). |
| `LLM_PARALLEL_SUMMARY_EXPERIENCE` | `true` | On **OpenAI**, run section rewrites in parallel when more than one pipeline is needed. On **Groq**, parallel runs only if `GROQ_ALLOW_PARALLEL_SECTION_REWRITES=true`. |
| `LLM_SINGLE_CALL_TAILOR` | `false` | If `true`, one LLM request rewrites all summary + experience + skills content (DOCX); PDF uses one tailoring call without a separate extract step. Faster; riskier on large resumes / Groq on_demand TPM. |

### OpenAI (paid API credits)

If you use **`OPENAI_API_KEY=sk-…`** and **do not** set `GROQ_API_KEY` or `OPENAI_BASE_URL`, traffic goes to OpenAI. Error **`insufficient_quota` (429)** means there are **no API credits** on that OpenAI project (ChatGPT “free” is not the same as API access). Add billing at [OpenAI billing](https://platform.openai.com/account/billing) or use Groq above.

## Running the app

**Uvicorn (recommended for development):**

```bash
uvicorn resume_app.main:app --reload --host 127.0.0.1 --port 8000
```

**Console entry point** (defined in `pyproject.toml`):

```bash
resume-app
```

This starts Uvicorn on `0.0.0.0:8000` without reload.

Open **http://127.0.0.1:8000/** in a browser, upload a `.docx` or `.pdf`, paste the job description, and submit. The tailored file downloads as `tailored_resume.docx`.

**Health check:** `GET http://127.0.0.1:8000/health`

## API

### `POST /api/tailor`

Multipart form:

| Field | Type | Description |
|-------|------|-------------|
| `resume` | file | `.docx` or `.pdf` |
| `job_description` | string | Min length 20 characters |

**Success:** `200` with body = DOCX bytes.

**Response headers (informative):**

- `X-Bullets-Rewritten` — number of experience bullets updated (DOCX) or rewritten from PDF.
- `X-Summary-Paragraphs` — number of summary/profile body paragraphs updated (DOCX) or rewritten from PDF.
- `X-Skills-Paragraphs` — number of skills/technologies body lines updated (DOCX) or rewritten from PDF.
- `X-Source-Format` — `docx` or `pdf`.
- `X-Processor-Note` — optional short message (e.g. PDF layout note or “no bullets detected”).

**Errors:** `400` (bad input / unsupported type), `503` (e.g. missing API key).

## Project layout

```text
src/resume_app/
  main.py                 # FastAPI app, static dashboard
  config.py               # Settings from environment / .env
  models/                 # Pydantic schemas
  docx/                   # Block iteration, experience + summary + skills detection, paragraph edits
  parsers/                # PDF text extraction
  services/
    llm.py                # OpenAI calls and JSON contracts
    processor.py          # DOCX vs PDF orchestration
static/                   # Dashboard HTML, CSS, JS
```

## Why it can feel slow (and how to speed it up)

Each tailoring run does **one or more HTTP requests** to the LLM. Wall time is mostly **network round-trips + model time**, not local DOCX I/O.

Typical causes:

- **Many experience bullets on Groq:** by default, bullets are rewritten in **batches** (`GROQ_REWRITE_BATCH_SIZE`, default 3) so **⌈bullets / 3⌉** requests—this is **not required by the API**; it avoids **TPM / huge JSON** failures on free tiers. Set **`GROQ_EXPERIENCE_BATCHED=false`** for **one** Groq request with **all** bullets (same idea as the non-Groq path; may hit limits on very long resumes).
- **Separate extract step on PDF (default):** one call to pull summary, skills, and experience from raw text, then rewrite calls. On **Groq**, those rewrites run **one after another** by default (TPM-safe). On **OpenAI**, they can run **in parallel** when `LLM_PARALLEL_SUMMARY_EXPERIENCE` is true.
- **DOCX with summary + experience + skills:** same rule—**sequential on Groq** unless you set **`GROQ_ALLOW_PARALLEL_SECTION_REWRITES=true`**; parallel on OpenAI when `LLM_PARALLEL_SUMMARY_EXPERIENCE` is true.

**Optional one-shot mode:** set **`LLM_SINGLE_CALL_TAILOR=true`** to use **one** LLM request for all DOCX summary + experience + skills rewrites, and **one** request for PDF tailoring (no separate extract call). This is faster but needs a **larger completion budget** and can fail on very long resumes or strict Groq limits—if that happens, turn it off again.

Ways to reduce latency:

| Approach | Trade-off |
|----------|-----------|
| Increase **`GROQ_REWRITE_BATCH_SIZE`** (e.g. 8–10) | Fewer API calls = faster, but larger requests can hit **TPM / 413** limits on free Groq. Ignored when **`GROQ_EXPERIENCE_BATCHED=false`** (one call for all bullets). |
| Set **`GROQ_EXPERIENCE_BATCHED=false`** | **One** Groq request rewrites **all** experience bullets regardless of count (uses a higher output cap). Fastest bullet path; may **413**, **json_validate_failed**, or truncate on huge resumes. |
| Use a **faster tier / model** on your provider | e.g. Groq’s small Llama instant models. |
| **Shorter job description** pasted in the form | Less input text per call. |
| Set **`LLM_SINGLE_CALL_TAILOR=true`** | **One** Groq/OpenAI call for all DOCX rewrites, **one** for PDF (fastest round-trips). May hit **output size / TPM** limits; turn off if you see errors or empty results. |

There is no single “instant” mode without fewer or smaller LLM calls while keeping the same quality bar.

## Limitations

- **PDF:** Output is a **new** Word document; typography and geometry of the PDF are **not** carried over. The UI and response headers explain this.
- **DOCX section detection** uses heuristics (e.g. “Professional Summary”, “Profile”, “Objective” for summary; “Skills”, “Technical Skills”, “Technologies” for skills; “Experience”, “Work experience” for experience). Unusual templates may need tuning in `docx/summary_section.py`, `docx/skills_section.py`, and `docx/experience_section.py`.
- **Run-level styling:** Each updated bullet uses one run; styling is taken from the **first** run of the original bullet. Bullets that intentionally mixed multiple fonts in one line may simplify to a single style.

## License

Specify your license here if you add one.
