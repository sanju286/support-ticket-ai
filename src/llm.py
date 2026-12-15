"""LLM transport layer.

Three zero-cost backends are supported behind one interface:

============  ===========================================================
Provider      Notes
============  ===========================================================
``ollama``    Fully local. Best option: no key, no rate limit, no egress.
``groq``      Free tier, OpenAI-compatible endpoint, needs ``GROQ_API_KEY``.
``huggingface`` Serverless inference router, needs ``HF_API_TOKEN``.
============  ===========================================================

``LLM_PROVIDER=auto`` (the default) probes Ollama, then Groq, then HuggingFace,
and finally reports that no LLM is available — at which point the caller falls
back to the deterministic query planner. Probing is cached so a stopped Ollama
server costs one 1.5 s timeout per minute, not per request.

Everything here is synchronous on purpose: FastAPI runs sync endpoints in a
threadpool, so a blocking HTTP call cannot stall the event loop.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

_PROBE_TTL_S = 60.0
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when a provider is reachable but fails to produce text."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "chars": len(self.text),
        }


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------
class LLMProvider:
    name = "base"
    kind = "remote"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = ""

    # -- to implement ----------------------------------------------------
    def is_available(self) -> bool:  # pragma: no cover - abstract
        raise NotImplementedError

    def _complete(self, system: str, user: str, temperature: float, max_tokens: int, json_mode: bool) -> str:
        raise NotImplementedError

    # -- public ----------------------------------------------------------
    def generate(
        self,
        system: str,
        user: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        started = time.perf_counter()
        text = self._complete(
            system=system,
            user=user,
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=self.settings.llm_max_tokens if max_tokens is None else max_tokens,
            json_mode=json_mode,
        )
        latency = (time.perf_counter() - started) * 1000
        return LLMResponse(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            latency_ms=latency,
        )

    def info(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "kind": self.kind}

    # -- helpers ---------------------------------------------------------
    def _post(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """POST with one retry on transient failures. Returns parsed JSON."""
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    headers={"Content-Type": "application/json", **(headers or {})},
                    timeout=self.settings.llm_timeout_s,
                )
                if response.status_code in _RETRY_STATUS and attempt == 0:
                    logger.warning("%s returned %s, retrying once", self.name, response.status_code)
                    time.sleep(1.0)
                    continue
                if response.status_code >= 400:
                    raise LLMError(
                        f"{self.name} HTTP {response.status_code}: {response.text[:300]}"
                    )
                return response.json()
            except requests.Timeout as exc:
                last_error = exc
                if attempt == 0:
                    continue
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.5)
                    continue
        raise LLMError(f"{self.name} request failed: {last_error}")


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------
class OllamaProvider(LLMProvider):
    name = "ollama"
    kind = "local"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.model = settings.ollama_model
        self.base_url = settings.ollama_base_url

    def is_available(self) -> bool:
        try:
            response = requests.get(
                f"{self.base_url}/api/tags", timeout=self.settings.ollama_probe_timeout_s
            )
            if response.status_code != 200:
                return False
            tags = response.json().get("models", [])
        except (requests.RequestException, ValueError):
            return False

        installed = [str(m.get("name", "")) for m in tags if m.get("name")]
        if not installed:
            logger.info("Ollama is running but has no models pulled (try: ollama pull %s)", self.model)
            return False

        resolved = self._resolve_model(installed)
        if resolved is None:
            logger.warning(
                "Ollama is running but model '%s' is not installed (available: %s)",
                self.model,
                ", ".join(installed),
            )
            return False

        if resolved != self.model:
            logger.info("Ollama model '%s' resolved to installed tag '%s'", self.model, resolved)
            self.model = resolved
        return True

    def _resolve_model(self, installed: list[str]) -> str | None:
        """Map the configured name onto an actually-installed tag.

        ``ollama pull llama3.2`` stores the tag ``llama3.2:3b`` or
        ``llama3.2:latest`` — calling the API with the bare name 404s, so the
        probe resolves it once and the resolved tag is used for every call.
        """
        if self.model in installed:
            return self.model
        if f"{self.model}:latest" in installed:
            return f"{self.model}:latest"
        if ":" not in self.model:
            same_base = [tag for tag in installed if tag.split(":")[0] == self.model]
            if same_base:
                return same_base[0]
        return None

    def _complete(self, system: str, user: str, temperature: float, max_tokens: int, json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "keep_alive": "30m",  # keep weights resident so follow-up queries stay fast
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"

        body = self._post(f"{self.base_url}/api/chat", payload)
        message = body.get("message") or {}
        content = message.get("content")
        if not content:
            raise LLMError(f"Ollama returned no content: {str(body)[:200]}")
        return str(content)


# ---------------------------------------------------------------------------
# OpenAI-compatible providers (Groq, HuggingFace router)
# ---------------------------------------------------------------------------
class _OpenAICompatibleProvider(LLMProvider):
    """Shared implementation for any /chat/completions endpoint."""

    supports_json_mode = True

    def __init__(self, settings: Settings, base_url: str, model: str, api_key: str) -> None:
        super().__init__(settings)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def is_available(self) -> bool:
        return bool(self.api_key)

    def _complete(self, system: str, user: str, temperature: float, max_tokens: int, json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode and self.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        body = self._post(
            f"{self.base_url}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"{self.name} returned an unexpected shape: {str(body)[:200]}") from exc
        if not content:
            raise LLMError(f"{self.name} returned empty content")
        return str(content)


class GroqProvider(_OpenAICompatibleProvider):
    name = "groq"
    kind = "remote-free-tier"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, settings.groq_base_url, settings.groq_model, settings.groq_api_key)


class HuggingFaceProvider(_OpenAICompatibleProvider):
    name = "huggingface"
    kind = "remote-free-tier"
    supports_json_mode = False

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, settings.hf_base_url, settings.hf_model, settings.hf_api_token)


# ---------------------------------------------------------------------------
# Registry / auto-detection
# ---------------------------------------------------------------------------
_PROVIDERS = {
    "ollama": OllamaProvider,
    "groq": GroqProvider,
    "huggingface": HuggingFaceProvider,
    "hf": HuggingFaceProvider,
}

_AUTO_ORDER = ("ollama", "groq", "huggingface")

_cache_lock = threading.Lock()
_cached_provider: LLMProvider | None = None
_cached_at: float = 0.0
_cached_key: str = ""

_status_lock = threading.Lock()
_cached_status: list[dict[str, Any]] | None = None
_cached_status_at: float = 0.0
_cached_status_key: str = ""


def _build(settings: Settings, name: str) -> LLMProvider | None:
    factory = _PROVIDERS.get(name)
    if factory is None:
        logger.error("Unknown LLM_PROVIDER '%s'; expected one of %s", name, ", ".join(_PROVIDERS))
        return None
    return factory(settings)


def get_llm(settings: Settings | None = None, force_refresh: bool = False) -> LLMProvider | None:
    """Return the active LLM provider, or ``None`` when no backend is usable."""
    global _cached_provider, _cached_at, _cached_key

    settings = settings or get_settings()
    cache_key = f"{settings.llm_provider}|{settings.ollama_model}|{settings.groq_model}|{settings.hf_model}"

    with _cache_lock:
        fresh = (
            not force_refresh
            and _cached_provider is not None
            and cache_key == _cached_key
            and (time.monotonic() - _cached_at) < _PROBE_TTL_S
        )
        if fresh:
            return _cached_provider

        resolved: LLMProvider | None = None
        if settings.llm_provider == "none":
            logger.info("LLM_PROVIDER=none - using the deterministic planner only.")
        elif settings.llm_provider == "auto":
            for name in _AUTO_ORDER:
                candidate = _build(settings, name)
                if candidate and candidate.is_available():
                    resolved = candidate
                    break
        else:
            candidate = _build(settings, settings.llm_provider)
            if candidate and candidate.is_available():
                resolved = candidate
            elif candidate:
                logger.warning(
                    "Configured LLM provider '%s' is unavailable (missing key or model).",
                    settings.llm_provider,
                )

        _cached_provider = resolved
        _cached_at = time.monotonic()
        _cached_key = cache_key

    if resolved:
        logger.info("LLM backend: %s (%s)", resolved.name, resolved.model)
    else:
        logger.warning("No LLM backend reachable - falling back to the deterministic planner.")
    return resolved


def provider_status(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Availability of every backend, for ``GET /health``.

    The probes are cached for :data:`_PROBE_TTL_S`; without that, every health
    poll from the dashboard re-reads Ollama's tag list and re-resolves the model
    name, which costs about a second per request and floods the log.
    """
    global _cached_status, _cached_status_at, _cached_status_key

    settings = settings or get_settings()
    cache_key = (
        f"{settings.llm_provider}|{settings.ollama_model}|{settings.groq_model}"
        f"|{settings.hf_model}|{settings.ollama_base_url}"
    )

    with _status_lock:
        if (
            _cached_status is not None
            and cache_key == _cached_status_key
            and (time.monotonic() - _cached_status_at) < _PROBE_TTL_S
        ):
            return [dict(item) for item in _cached_status]

        statuses: list[dict[str, Any]] = []
        for name in _AUTO_ORDER:
            provider = _build(settings, name)
            if provider is None:  # pragma: no cover
                continue
            try:
                available = provider.is_available()
            except Exception as exc:  # pragma: no cover - defensive
                available = False
                logger.debug("Availability probe failed for %s: %s", name, exc)
            statuses.append({**provider.info(), "available": available})

        _cached_status = [dict(item) for item in statuses]
        _cached_status_at = time.monotonic()
        _cached_status_key = cache_key
        return [dict(item) for item in _cached_status]


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------
def extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of the first JSON object in a text response.

    Handles ```json fences, prose preambles and trailing commentary, which small
    local models produce even when told to respond with JSON only.
    """
    if not text:
        return None

    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
        candidate = candidate.strip()

    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass

    # Scan for the first balanced {...} block.
    start = candidate.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(candidate)):
            char = candidate[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(candidate[start : index + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = candidate.find("{", start + 1)
    return None
