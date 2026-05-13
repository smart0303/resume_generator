import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from resume_app import __version__
from resume_app.services.processor import tailor_resume

logger = logging.getLogger(__name__)

app = FastAPI(title="Resume tailor", version=__version__)

_STATIC = Path(__file__).resolve().parent.parent.parent / "static"
if _STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    index = _STATIC / "index.html"
    if index.is_file():
        return index.read_text(encoding="utf-8")
    return "<p>Dashboard missing. Add static/index.html</p>"


def _ascii_header_value(value: str, max_len: int = 900) -> str:
    """HTTP response headers must be latin-1; non-ASCII causes ASGI encode errors."""
    return value[:max_len].encode("ascii", errors="replace").decode("ascii")


@app.post("/api/tailor")
async def api_tailor(
    resume: UploadFile = File(..., description="DOCX or PDF resume"),
    job_description: str = Form(..., min_length=20),
):
    name = resume.filename or "resume"
    data = await resume.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        out_bytes, fmt, n_bullets, n_summary, n_skills, note = tailor_resume(data, name, job_description)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        logger.exception("POST /api/tailor failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    out_name = "tailored_resume.docx"
    headers = {
        "X-Bullets-Rewritten": str(n_bullets),
        "X-Summary-Paragraphs": str(n_summary),
        "X-Skills-Paragraphs": str(n_skills),
        "X-Source-Format": fmt.value,
    }
    if note:
        headers["X-Processor-Note"] = _ascii_header_value(note)

    return StreamingResponse(
        iter([out_bytes]),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            **headers,
            "Content-Disposition": f'attachment; filename="{out_name}"',
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


def run() -> None:
    import uvicorn

    uvicorn.run("resume_app.main:app", host="0.0.0.0", port=8000, reload=False)
