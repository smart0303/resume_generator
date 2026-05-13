from functools import lru_cache
from typing import Optional

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GROQ_DEFAULT_BASE = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "llama-3.1-8b-instant"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str = ""
    """If set, used as the API key when OPENAI_API_KEY is empty; also defaults base URL to Groq."""

    openai_api_key: str = ""
    """API key for api.openai.com or for the server at openai_base_url (e.g. Groq)."""

    openai_model: str = "gpt-4o-mini"
    """Model id on the chosen server (e.g. gpt-4o-mini on OpenAI, llama-3.1-8b-instant on Groq)."""

    openai_base_url: Optional[str] = None
    """If set, use an OpenAI-compatible HTTP API (e.g. https://api.groq.com/openai/v1 for Groq)."""

    openai_use_json_object: bool = True
    """If True, request JSON object responses (supported by OpenAI; set False if your provider errors on this)."""

    openai_max_tokens: int = 8192
    """Max completion tokens per request (raise if JSON mode fails with 'max completion tokens reached')."""

    groq_rewrite_batch_size: int = 3
    """When ``groq_experience_batched`` is True: how many experience bullets per Groq request (smaller = smaller JSON per call)."""

    groq_experience_batched: bool = True
    """If True (default), split experience bullets across multiple Groq requests on low TPM tiers. If False, always one request for all bullets (faster; may hit TPM/output limits)."""

    groq_max_resume_chars: int = 3000
    """Resume excerpt size (chars) included in each Groq rewrite request."""

    groq_max_jd_chars: int = 3000
    """Job description excerpt size (chars) for each Groq rewrite request."""

    groq_max_output_tokens: int = 1536
    """Initial max completion tokens per Groq call; retries may bump up to stay under ``groq_max_output_retry_ceiling``."""

    groq_max_output_retry_ceiling: int = 4096
    """On ``json_validate_failed`` / truncated JSON, retries may raise ``max_tokens`` up to this cap (still ≤ ``OPENAI_MAX_TOKENS``)."""

    groq_extract_resume_chars: int = 8000
    """Max resume characters sent for PDF section extraction when using Groq."""

    groq_allow_parallel_section_rewrites: bool = False
    """If True on Groq, summary/experience/skills rewrites may run in parallel (faster, spikes TPM). Default False."""

    llm_parallel_summary_experience: bool = True
    """When multiple section rewrites need LLM calls, run them concurrently (faster on OpenAI; ignored on Groq unless groq_allow_parallel_section_rewrites)."""

    llm_single_call_tailor: bool = False
    """If True, use one LLM request for all summary + experience + skills rewrites (faster; may hit output/TPM limits on Groq on_demand)."""

    @field_validator("groq_rewrite_batch_size", mode="after")
    @classmethod
    def _clamp_batch(cls, v: int) -> int:
        return max(1, min(v, 20))

    @field_validator("groq_max_output_retry_ceiling", mode="after")
    @classmethod
    def _clamp_groq_retry_ceiling(cls, v: int) -> int:
        return max(1024, min(v, 32_768))

    @field_validator("openai_max_tokens", mode="before")
    @classmethod
    def _coerce_max_tokens(cls, v: object) -> int:
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
        if isinstance(v, (int, float)):
            return int(v)
        return 8192

    @field_validator("openai_max_tokens", mode="after")
    @classmethod
    def _clamp_max_tokens(cls, v: int) -> int:
        return max(256, min(v, 128_000))

    @field_validator("openai_base_url", mode="before")
    @classmethod
    def _empty_base_url_to_none(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, str):
            s = v.strip().rstrip("/")
            return s or None
        return str(v)

    @model_validator(mode="after")
    def _apply_groq_shortcut(self) -> "Settings":
        """
        Minimal Groq .env: set GROQ_API_KEY (and optionally OPENAI_MODEL).
        Does nothing if OPENAI_API_KEY is set to a different value (real OpenAI key).
        """
        g = (self.groq_api_key or "").strip()
        if not g:
            return self
        o = (self.openai_api_key or "").strip()
        if o and o != g:
            return self
        if not o:
            self.openai_api_key = g
        if self.openai_base_url is None:
            self.openai_base_url = GROQ_DEFAULT_BASE
        if (self.openai_model or "").strip() in ("", "gpt-4o-mini"):
            self.openai_model = GROQ_DEFAULT_MODEL
        return self

    def uses_groq_api(self) -> bool:
        return "groq.com" in (self.openai_base_url or "").lower()


@lru_cache
def get_settings() -> Settings:
    return Settings()
