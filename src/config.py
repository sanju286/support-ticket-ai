"""Central configuration.

Every tunable lives here so the rest of the code never reaches for ``os.environ``
directly. Values are resolved in this order:

1. Process environment variables
2. ``.env`` file at the project root (parsed by the tiny loader below)
3. Hard-coded defaults

The module intentionally has **no third-party dependencies** so that
``import src.config`` always works, even before ``pip install -r requirements.txt``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def _load_dotenv() -> None:
    """Parse a ``.env`` file into ``os.environ`` without overwriting real env vars."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:  # pragma: no cover - unreadable file is not fatal
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv()


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env_str(name, "true" if default else "false").lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    # --- data -------------------------------------------------------------
    source_path: Path = field(default_factory=lambda: Path(_env_str("DATA_PATH", str(DATA_DIR))))
    db_path: Path = field(default_factory=lambda: Path(_env_str("DB_PATH", str(DATA_DIR / "tickets.db"))))
    csv_cache_path: Path = field(default_factory=lambda: Path(_env_str("CSV_CACHE_PATH", str(DATA_DIR / "support_tickets.csv"))))

    # --- LLM --------------------------------------------------------------
    # auto = ollama -> groq -> huggingface -> deterministic fallback
    llm_provider: str = field(default_factory=lambda: _env_str("LLM_PROVIDER", "auto").lower())
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 60.0))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 700))
    llm_self_correct_attempts: int = field(default_factory=lambda: _env_int("LLM_SELF_CORRECT_ATTEMPTS", 1))
    enable_llm_commentary: bool = field(default_factory=lambda: _env_bool("ENABLE_LLM_COMMENTARY", True))

    ollama_base_url: str = field(default_factory=lambda: _env_str("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"))
    ollama_model: str = field(default_factory=lambda: _env_str("OLLAMA_MODEL", "llama3.2"))
    ollama_probe_timeout_s: float = field(default_factory=lambda: _env_float("OLLAMA_PROBE_TIMEOUT_S", 1.5))

    groq_api_key: str = field(default_factory=lambda: _env_str("GROQ_API_KEY", ""))
    groq_base_url: str = field(default_factory=lambda: _env_str("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"))
    groq_model: str = field(default_factory=lambda: _env_str("GROQ_MODEL", "llama-3.1-8b-instant"))

    hf_api_token: str = field(default_factory=lambda: _env_str("HF_API_TOKEN", ""))
    hf_base_url: str = field(default_factory=lambda: _env_str("HF_BASE_URL", "https://router.huggingface.co/v1").rstrip("/"))
    hf_model: str = field(default_factory=lambda: _env_str("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))

    # --- query execution --------------------------------------------------
    max_result_rows: int = field(default_factory=lambda: _env_int("MAX_RESULT_ROWS", 500))
    query_timeout_s: float = field(default_factory=lambda: _env_float("QUERY_TIMEOUT_S", 10.0))

    # --- anomaly detection ------------------------------------------------
    sla_hours: float = field(default_factory=lambda: _env_float("SLA_HOURS", 24.0))
    stale_hours: float = field(default_factory=lambda: _env_float("STALE_HOURS", 168.0))
    robust_z_threshold: float = field(default_factory=lambda: _env_float("ROBUST_Z_THRESHOLD", 3.5))
    min_peer_group: int = field(default_factory=lambda: _env_int("MIN_PEER_GROUP", 15))

    # --- servers ----------------------------------------------------------
    api_host: str = field(default_factory=lambda: _env_str("API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    ui_port: int = field(default_factory=lambda: _env_int("UI_PORT", 8501))
    api_base_url: str = field(default_factory=lambda: _env_str("API_BASE_URL", "http://127.0.0.1:8000"))
    cors_origins: str = field(default_factory=lambda: _env_str("CORS_ORIGINS", "*"))

    log_level: str = field(default_factory=lambda: _env_str("LOG_LEVEL", "INFO").upper())

    def as_public_dict(self) -> dict:
        """Settings safe to expose over the API (secrets redacted)."""
        return {
            "llm_provider": self.llm_provider,
            "ollama_model": self.ollama_model,
            "groq_model": self.groq_model,
            "hf_model": self.hf_model,
            "max_result_rows": self.max_result_rows,
            "sla_hours": self.sla_hours,
            "stale_hours": self.stale_hours,
            "robust_z_threshold": self.robust_z_threshold,
            "enable_llm_commentary": self.enable_llm_commentary,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
