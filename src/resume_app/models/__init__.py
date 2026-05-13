from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SourceFormat(str, Enum):
    DOCX = "docx"
    PDF = "pdf"


class TailorRequest(BaseModel):
    """Optional API body fields when not using multipart."""

    job_description: str = Field(..., min_length=20, description="Full job description text")


class TailorResult(BaseModel):
    format: SourceFormat
    bullets_rewritten: int
    summary_paragraphs_rewritten: int = 0
    skills_paragraphs_rewritten: int = 0
    note: Optional[str] = None
