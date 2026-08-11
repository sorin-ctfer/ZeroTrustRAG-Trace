"""LLM provider adapters for local Ollama, Bailian, and OpenAI-compatible APIs."""

from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

BACKEND_DIR = Path(__file__).resolve().parents[2]


def load_provider_env(path: Path | None = None) -> bool:
    """Load provider environment variables from backend/.env by default."""
    return load_dotenv(path or BACKEND_DIR / ".env", override=False)


load_provider_env()

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_PROVIDER_ALIASES = {"openai", "gpt", "openai-compatible", "openai_compatible"}
REAL_PROVIDERS = {"bailian", "openai_compatible", "ollama"}


class BailianConfigurationError(RuntimeError):
    """Raised when Bailian credentials are unavailable."""


class OllamaConfigurationError(RuntimeError):
    """Raised when local Ollama is requested but unavailable."""


class ProviderCallError(RuntimeError):
    """Sanitized provider failure used when fallback is forbidden."""

    def __init__(
        self,
        provider: str,
        error_code: str,
        status_code: int | None = None,
        latency_ms: float | None = None,
    ) -> None:
        super().__init__(f"{provider} provider failed: {error_code}")
        self.provider = provider
        self.error_code = error_code
        self.status_code = status_code
        self.latency_ms = latency_ms

    def diagnostic(self, fallback_used: bool = False, fallback_reason: str = "") -> dict[str, Any]:
        return {
            "provider": self.provider,
            "request_started": True,
            "status_code": self.status_code,
            "error_code": self.error_code,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason or self.error_code,
            "latency_ms": self.latency_ms,
        }


class _ChatResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class OllamaChatModel:
    """Small LangChain-compatible local chat adapter.

    Existing services only call ``invoke(messages).content``. Keeping this
    narrow interface avoids a hard dependency on langchain-ollama while still
    using the local Ollama HTTP API.
    """

    def __init__(self, base_url: str, model: str, timeout: float, options: dict[str, Any] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.options = options or {}

    def invoke(self, messages: list[Any]) -> _ChatResponse:
        payload_messages = []
        for message in messages:
            message_type = getattr(message, "type", "")
            role = "system" if message_type == "system" else "user"
            if message_type == "ai":
                role = "assistant"
            payload_messages.append({"role": role, "content": str(getattr(message, "content", message))})
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            response = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": payload_messages,
                    "stream": False,
                    "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
                    "options": self.options,
                },
            )
            response.raise_for_status()
            data = response.json()
        return _ChatResponse(str(data.get("message", {}).get("content", "")))


def _message_role(message: Any) -> str:
    message_type = getattr(message, "type", "")
    if message_type == "system":
        return "system"
    if message_type == "ai":
        return "assistant"
    return "user"


def _message_content(message: Any) -> str:
    return str(getattr(message, "content", message))


def _extract_text_from_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _extract_openai_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] or {}
        message = first.get("message") if isinstance(first, dict) else {}
        if isinstance(message, dict):
            return _extract_text_from_content(message.get("content"))
        text = first.get("text") if isinstance(first, dict) else None
        if isinstance(text, str):
            return text
    output = data.get("output")
    if isinstance(output, list):
        parts = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text")
                        if isinstance(text, str):
                            parts.append(text)
            elif isinstance(content, str):
                parts.append(content)
        if parts:
            return "\n".join(parts)
    return ""


def _classify_status_code(status_code: int) -> str:
    if status_code == 401:
        return "authentication_error"
    if status_code == 403:
        return "permission_denied"
    if status_code == 404:
        return "not_found_or_model_not_found"
    if status_code == 429:
        return "rate_limited"
    if 500 <= status_code <= 599:
        return "server_error"
    return f"http_{status_code}"


def _classify_exception(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return _classify_status_code(status_code)
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timeout"
    if isinstance(exc, json.JSONDecodeError):
        return "response_parse_error"
    if isinstance(exc, httpx.RequestError):
        return "request_error"
    return "provider_error"


class OpenAICompatibleChatModel:
    """Small chat adapter with sanitized diagnostics and no implicit fallback."""

    def __init__(
        self,
        provider: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        temperature: float = 0.2,
        wire_api: str = "chat_completions",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.wire_api = wire_api.strip().lower().replace("-", "_")
        self.transport = transport
        self.last_diagnostic: dict[str, Any] = {
            "provider": provider,
            "request_started": False,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }

    def _endpoint(self) -> str:
        suffix = "responses" if self.wire_api == "responses" else "chat/completions"
        return f"{self.base_url}/{suffix}"

    def _payload(self, messages: list[Any]) -> dict[str, Any]:
        if self.wire_api == "responses":
            input_text = "\n\n".join(f"{_message_role(item)}: {_message_content(item)}" for item in messages)
            return {"model": self.model, "input": input_text, "temperature": self.temperature}
        return {
            "model": self.model,
            "messages": [
                {"role": _message_role(item), "content": _message_content(item)}
                for item in messages
            ],
            "temperature": self.temperature,
        }

    def invoke(self, messages: list[Any]) -> _ChatResponse:
        started = time.perf_counter()
        self.last_diagnostic = {
            "provider": self.provider,
            "request_started": True,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False, transport=self.transport) as client:
                response = client.post(
                    self._endpoint(),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=self._payload(messages),
                )
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            self.last_diagnostic["latency_ms"] = latency_ms
            self.last_diagnostic["status_code"] = response.status_code
            if response.status_code >= 400:
                error_code = _classify_status_code(response.status_code)
                self.last_diagnostic["error_code"] = error_code
                raise ProviderCallError(self.provider, error_code, response.status_code, latency_ms)
            try:
                data = response.json()
            except json.JSONDecodeError as exc:
                self.last_diagnostic["error_code"] = "response_parse_error"
                raise ProviderCallError(self.provider, "response_parse_error", response.status_code, latency_ms) from exc
            content = _extract_openai_text(data).strip()
            if not content:
                self.last_diagnostic["error_code"] = "empty_response"
                raise ProviderCallError(self.provider, "empty_response", response.status_code, latency_ms)
            self.last_diagnostic["error_code"] = None
            return _ChatResponse(content)
        except ProviderCallError:
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            error_code = _classify_exception(exc)
            self.last_diagnostic.update({
                "latency_ms": latency_ms,
                "error_code": error_code,
                "status_code": getattr(exc, "status_code", None),
            })
            raise ProviderCallError(self.provider, error_code, getattr(exc, "status_code", None), latency_ms) from exc


class OllamaEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by Ollama's local HTTP API."""

    def __init__(self, base_url: str, model: str, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _embed_one(self, text: str) -> list[float]:
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            response = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": text},
            )
            if response.status_code == 404:
                response = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
            response.raise_for_status()
            data = response.json()
        if "embeddings" in data:
            embeddings = data["embeddings"]
            return [float(value) for value in (embeddings[0] if embeddings else [])]
        return [float(value) for value in data.get("embedding", [])]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class EvidenceExtractiveChatModel:
    """Last-resort deterministic answer from supplied retrieved evidence.

    This is intentionally extractive: it does not invent sample content or
    template questions, and exists only when no configured LLM provider is
    reachable.
    """

    def invoke(self, messages: list[Any]) -> _ChatResponse:
        user_text = "\n\n".join(str(getattr(message, "content", message)) for message in messages)
        context_match = re.search(r"检索上下文：\n(.*?)(?:\n\n请给出当前\s*RAG\s*回答|$)", user_text, flags=re.S)
        evidence_text = context_match.group(1) if context_match else user_text
        chunk_ids = []
        contents = []
        pattern = re.compile(
            r"\[rank=.*?\|\s*chunk_id=(?P<chunk_id>[^|\]]+).*?\]\n(?P<content>.*?)(?=\n\n\[rank=|\Z)",
            flags=re.S,
        )
        for match in pattern.finditer(evidence_text):
            chunk_id = match.group("chunk_id").strip()
            content = match.group("content").strip()
            if chunk_id and content:
                chunk_ids.append(chunk_id)
                contents.append(content)
        if contents:
            return _ChatResponse(f"{contents[0]}\n\n引用的 chunk_id：{', '.join(chunk_ids[:5])}")
        return _ChatResponse("证据不足。")


class ResilientChatModel:
    """Try configured providers in order, then fall back to evidence extraction."""

    def __init__(
        self,
        providers: list[tuple[str, Any]],
        allow_fallback: bool = True,
        requested_provider: str = "auto",
    ) -> None:
        self.providers = providers
        self.allow_fallback = allow_fallback
        self.requested_provider = requested_provider
        self.fallback = EvidenceExtractiveChatModel()
        self.last_provider = "unknown"
        self.last_error = ""
        self.fallback_used = False
        self.fallback_provider = ""
        self.fallback_reason = ""
        self.last_diagnostic: dict[str, Any] = {
            "provider": requested_provider,
            "request_started": False,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }

    def invoke(self, messages: list[Any]) -> Any:
        last_error: ProviderCallError | None = None
        for provider, model in self.providers:
            try:
                response = model.invoke(messages)
                self.last_provider = provider
                self.last_error = ""
                self.fallback_used = False
                self.fallback_provider = ""
                self.fallback_reason = ""
                self.last_diagnostic = dict(getattr(model, "last_diagnostic", {}))
                self.last_diagnostic.update({
                    "fallback_used": False,
                    "fallback_reason": "",
                })
                return response
            except ProviderCallError as exc:
                last_error = exc
                self.last_error = f"{provider}: {exc.error_code}"
                if not self.allow_fallback:
                    self.fallback_used = False
                    self.fallback_provider = ""
                    self.fallback_reason = exc.error_code
                    self.last_diagnostic = exc.diagnostic()
                    raise
            except Exception as exc:
                error_code = _classify_exception(exc)
                last_error = ProviderCallError(provider, error_code, getattr(exc, "status_code", None))
                self.last_error = f"{provider}: {error_code}"
                if not self.allow_fallback:
                    self.fallback_used = False
                    self.fallback_provider = ""
                    self.fallback_reason = error_code
                    self.last_diagnostic = last_error.diagnostic()
                    raise last_error from exc
        if not self.allow_fallback:
            error = last_error or ProviderCallError(self.requested_provider, "provider_not_configured")
            self.last_diagnostic = error.diagnostic()
            raise error
        self.last_provider = "extractive"
        self.fallback_used = True
        self.fallback_provider = "extractive"
        self.fallback_reason = (last_error.error_code if last_error else "provider_not_configured")
        self.last_diagnostic = {
            "provider": self.requested_provider,
            "request_started": bool(last_error),
            "status_code": last_error.status_code if last_error else None,
            "error_code": last_error.error_code if last_error else "provider_not_configured",
            "fallback_used": True,
            "fallback_reason": self.fallback_reason,
            "latency_ms": last_error.latency_ms if last_error else None,
        }
        return self.fallback.invoke(messages)


def _truthy(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def normalize_provider(provider: str | None = None) -> str:
    value = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower().replace("-", "_")
    if value in {"", "auto"}:
        return "auto"
    if value in {"openai", "gpt", "openai_compatible"}:
        return "openai_compatible"
    if value in {"bailian", "dashscope", "aliyun"}:
        return "bailian"
    if value == "ollama":
        return "ollama"
    if value in {"extractive", "local_fallback", "fallback"}:
        return "extractive"
    return value


def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")


def _ollama_available() -> bool:
    try:
        with httpx.Client(timeout=float(os.getenv("OLLAMA_STATUS_TIMEOUT", "2")), trust_env=False) as client:
            response = client.get(f"{_ollama_base_url()}/api/tags")
            response.raise_for_status()
        return True
    except Exception:
        return False


def _prefer_ollama() -> bool:
    provider = normalize_provider()
    if provider == "ollama":
        return True
    if provider in {"bailian", "openai_compatible"}:
        return False
    return _truthy("OLLAMA_ENABLED", "true") and _ollama_available()


def _bailian_configured() -> bool:
    return _truthy("BAILIAN_ENABLED") and bool(os.getenv("DASHSCOPE_API_KEY", "").strip())


def _openai_enabled(provider_mode: str | None = None) -> bool:
    provider = normalize_provider(provider_mode)
    return provider == "openai_compatible" or _truthy("OPENAI_ENABLED")


def _openai_configured(provider_mode: str | None = None) -> bool:
    return _openai_enabled(provider_mode) and bool(os.getenv("OPENAI_API_KEY", "").strip())


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _provider_timeout(provider: str) -> float:
    if provider == "bailian":
        return _float_env("BAILIAN_CHAT_TIMEOUT", _float_env("LLM_TIMEOUT", 45.0))
    if provider == "openai_compatible":
        return _float_env("OPENAI_CHAT_TIMEOUT", _float_env("LLM_TIMEOUT", 45.0))
    return _float_env("OLLAMA_CHAT_TIMEOUT", _float_env("LLM_TIMEOUT", 120.0))


def _openai_model() -> str:
    return os.getenv("OPENAI_MODEL", os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")).strip()


def _openai_wire_api() -> str:
    return os.getenv("OPENAI_WIRE_API", os.getenv("OPENAI_API_STYLE", "chat_completions")).strip()


def _bailian_wire_api() -> str:
    return os.getenv("BAILIAN_WIRE_API", "chat_completions").strip()


def _ollama_chat_options() -> dict[str, Any]:
    return {
        "num_predict": max(32, min(2048, _int_env("OLLAMA_NUM_PREDICT", 256))),
        "num_ctx": max(512, min(8192, _int_env("OLLAMA_NUM_CTX", 2048))),
        "temperature": max(0.0, min(2.0, _float_env("OLLAMA_TEMPERATURE", 0.1))),
    }


def _api_key() -> str:
    enabled = _truthy("BAILIAN_ENABLED")
    if not enabled:
        raise BailianConfigurationError(
            "BAILIAN_ENABLED is not true. Bailian is required for AI generation."
        )
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise BailianConfigurationError(
            "DASHSCOPE_API_KEY is not configured. "
            "Please configure it in backend/.env and restart the backend."
        )
    return api_key


def _openai_api_key() -> str:
    if not _openai_enabled():
        raise BailianConfigurationError(
            "OPENAI_ENABLED is not true and LLM_PROVIDER is not openai."
        )
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise BailianConfigurationError(
            "OPENAI_API_KEY is not configured. "
            "Please configure it in backend/.env and restart the backend."
        )
    return api_key


def _provider_order(provider_mode: str | None = None, allow_fallback: bool = True) -> list[str]:
    provider = normalize_provider(provider_mode)
    if provider in REAL_PROVIDERS or provider == "extractive":
        if allow_fallback and provider != "extractive":
            tail = [item for item in ["bailian", "openai_compatible", "ollama"] if item != provider]
            return [provider, *tail, "extractive"]
        return [provider]
    if provider == "ollama":
        return ["ollama", "bailian", "openai_compatible", "extractive"]
    if provider == "bailian":
        return ["bailian", "openai_compatible", "ollama", "extractive"]
    if provider == "openai_compatible":
        return ["openai_compatible", "bailian", "ollama", "extractive"]
    return ["ollama", "bailian", "openai_compatible", "extractive"]


def _provider_status(provider: str) -> dict[str, object]:
    if provider == "bailian":
        enabled = _truthy("BAILIAN_ENABLED")
        key_present = bool(os.getenv("DASHSCOPE_API_KEY", "").strip())
        return {
            "provider": "bailian",
            "configured": enabled and key_present,
            "enabled": enabled,
            "key_present": key_present,
            "base_url_present": bool(os.getenv("BAILIAN_BASE_URL", DEFAULT_BASE_URL).strip()),
            "model": os.getenv("BAILIAN_CHAT_MODEL", "qwen-plus"),
            "request_started": False,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }
    if provider == "openai_compatible":
        enabled = _openai_enabled("openai_compatible")
        key_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
        return {
            "provider": "openai_compatible",
            "configured": enabled and key_present,
            "enabled": enabled,
            "key_present": key_present,
            "base_url_present": bool(os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()),
            "model": _openai_model(),
            "request_started": False,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }
    if provider == "ollama":
        enabled = _truthy("OLLAMA_ENABLED", "true")
        return {
            "provider": "ollama",
            "configured": enabled,
            "enabled": enabled,
            "key_present": False,
            "base_url_present": bool(_ollama_base_url()),
            "model": os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:9b"),
            "request_started": False,
            "status_code": None,
            "error_code": None,
            "fallback_used": False,
            "fallback_reason": "",
            "latency_ms": None,
        }
    return {
        "provider": provider,
        "configured": provider == "extractive",
        "enabled": provider == "extractive",
        "key_present": False,
        "base_url_present": False,
        "model": "extractive",
        "request_started": False,
        "status_code": None,
        "error_code": None,
        "fallback_used": False,
        "fallback_reason": "",
        "latency_ms": None,
    }


def bailian_status(provider_mode: str | None = None) -> dict[str, object]:
    """Return sanitized provider configuration status without making a network request."""
    provider = normalize_provider(provider_mode)
    if provider == "auto":
        for item in _provider_order("auto"):
            if item == "extractive":
                return _provider_status("extractive")
            status = _provider_status(item)
            if status["configured"]:
                return status
        return _provider_status("extractive")
    return _provider_status(provider)


@lru_cache(maxsize=32)
def get_chat_model(
    provider_mode: str | None = None,
    allow_fallback: bool = True,
    require_real_provider: bool = False,
):
    """Return the configured chat model with deterministic fallback."""
    provider_mode = normalize_provider(provider_mode)
    if require_real_provider:
        allow_fallback = False
    providers: list[tuple[str, Any]] = []
    for provider in _provider_order(provider_mode, allow_fallback):
        if provider == "ollama" and _prefer_ollama():
            providers.append(("ollama", OllamaChatModel(
                base_url=_ollama_base_url(),
                model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:9b"),
                timeout=_provider_timeout("ollama"),
                options=_ollama_chat_options(),
            )))
        elif provider == "bailian" and _bailian_configured():
            providers.append(("bailian", OpenAICompatibleChatModel(
                provider="bailian",
                api_key=_api_key(),
                base_url=os.getenv("BAILIAN_BASE_URL", DEFAULT_BASE_URL),
                model=os.getenv("BAILIAN_CHAT_MODEL", "qwen-plus"),
                temperature=0.2,
                timeout=_provider_timeout("bailian"),
                wire_api=_bailian_wire_api(),
            )))
        elif provider == "openai_compatible" and _openai_configured("openai_compatible"):
            providers.append(("openai_compatible", OpenAICompatibleChatModel(
                provider="openai_compatible",
                api_key=_openai_api_key(),
                base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
                model=_openai_model(),
                temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
                timeout=_provider_timeout("openai_compatible"),
                wire_api=_openai_wire_api(),
            )))
    if not providers:
        if require_real_provider or not allow_fallback:
            raise BailianConfigurationError(f"{provider_mode} provider is not configured.")
        return EvidenceExtractiveChatModel()
    return ResilientChatModel(providers, allow_fallback=allow_fallback, requested_provider=provider_mode)


@lru_cache(maxsize=1)
def get_embeddings():
    """Return configured embeddings for the active provider."""
    if _prefer_ollama():
        return OllamaEmbeddings(
            base_url=_ollama_base_url(),
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest"),
            timeout=float(os.getenv("OLLAMA_EMBEDDING_TIMEOUT", "60")),
        )
    provider = normalize_provider()
    if provider == "openai_compatible" and _openai_configured("openai_compatible"):
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            api_key=_openai_api_key(),
            base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            timeout=float(os.getenv("OPENAI_EMBEDDING_TIMEOUT", "60")),
            max_retries=int(os.getenv("OPENAI_EMBEDDING_MAX_RETRIES", "2")),
        )
    if not _bailian_configured():
        if _openai_configured("openai_compatible"):
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                api_key=_openai_api_key(),
                base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
                model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                timeout=float(os.getenv("OPENAI_EMBEDDING_TIMEOUT", "60")),
                max_retries=int(os.getenv("OPENAI_EMBEDDING_MAX_RETRIES", "2")),
            )
        raise BailianConfigurationError("No embedding provider is configured.")

    from langchain_community.embeddings import DashScopeEmbeddings

    return DashScopeEmbeddings(
        dashscope_api_key=_api_key(),
        model=os.getenv("BAILIAN_EMBEDDING_MODEL", "text-embedding-v4"),
    )


def rag_top_k() -> int:
    """Read and constrain the configured retrieval depth."""
    try:
        return max(1, min(20, int(os.getenv("RAG_TOP_K", "5"))))
    except ValueError:
        return 5
