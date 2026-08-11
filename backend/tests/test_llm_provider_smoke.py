from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from langchain_core.messages import HumanMessage

from app.services import bailian_llm_service as llm
from app.services.bailian_llm_service import (
    OpenAICompatibleChatModel,
    ProviderCallError,
    ResilientChatModel,
)


class FakeResponse:
    content = "OK"


class FakeRealModel:
    last_provider = "bailian"
    fallback_used = False
    last_diagnostic = {
        "provider": "bailian",
        "request_started": True,
        "status_code": 200,
        "error_code": None,
        "fallback_used": False,
        "fallback_reason": "",
        "latency_ms": 12.0,
    }

    def invoke(self, messages):
        return FakeResponse()


def _clear_provider_cache() -> None:
    llm.get_chat_model.cache_clear()
    llm.get_embeddings.cache_clear()


def test_dotenv_provider_config_loads_without_exposing_value(monkeypatch, tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("DASHSCOPE_API_KEY=test-dotenv-key\nBAILIAN_ENABLED=true\n", encoding="utf-8")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("BAILIAN_ENABLED", raising=False)

    assert llm.load_provider_env(env_path) is True
    status = llm.bailian_status("bailian")
    serialized = json.dumps(status, ensure_ascii=False)

    assert status["configured"] is True
    assert status["key_present"] is True
    assert "test-dotenv-key" not in serialized


def test_explicit_provider_selection_uses_canonical_names(monkeypatch) -> None:
    monkeypatch.setenv("BAILIAN_ENABLED", "true")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-bailian-key")
    monkeypatch.setenv("OPENAI_ENABLED", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OLLAMA_ENABLED", "false")
    _clear_provider_cache()

    bailian = llm.get_chat_model("bailian", allow_fallback=False, require_real_provider=True)
    openai = llm.get_chat_model("openai_compatible", allow_fallback=False, require_real_provider=True)

    assert [provider for provider, _ in bailian.providers] == ["bailian"]
    assert [provider for provider, _ in openai.providers] == ["openai_compatible"]
    assert llm.bailian_status("openai")["provider"] == "openai_compatible"


def test_require_real_provider_blocks_extract_fallback() -> None:
    class BrokenModel:
        def invoke(self, messages):
            raise ProviderCallError("bailian", "authentication_error", 401, 10.0)

    model = ResilientChatModel([("bailian", BrokenModel())], allow_fallback=False, requested_provider="bailian")

    with pytest.raises(ProviderCallError) as exc:
        model.invoke([HumanMessage(content="请只输出 OK")])

    assert exc.value.error_code == "authentication_error"
    assert model.fallback_used is False
    assert model.last_provider != "extractive"


@pytest.mark.parametrize("provider", ["bailian", "openai_compatible"])
def test_real_mode_failures_do_not_switch_to_extract(provider: str) -> None:
    class BrokenModel:
        def invoke(self, messages):
            raise ProviderCallError(provider, "permission_denied", 403, 8.0)

    model = ResilientChatModel([(provider, BrokenModel())], allow_fallback=False, requested_provider=provider)

    with pytest.raises(ProviderCallError):
        model.invoke([HumanMessage(content="请只输出 OK")])

    assert model.fallback_used is False
    assert model.last_provider != "extractive"


def test_business_mode_allows_fallback_and_records_reason() -> None:
    class BrokenModel:
        def invoke(self, messages):
            raise ProviderCallError("bailian", "server_error", 500, 18.0)

    model = ResilientChatModel([("bailian", BrokenModel())], allow_fallback=True, requested_provider="auto")
    result = model.invoke([HumanMessage(content="[chunk_id=TRUSTED-unit]\n可信证据")])

    assert result.content.startswith("可信证据")
    assert model.last_provider == "extractive"
    assert model.fallback_used is True
    assert model.fallback_reason == "server_error"


def _mock_model(handler) -> OpenAICompatibleChatModel:
    return OpenAICompatibleChatModel(
        provider="bailian",
        base_url="https://example.test/v1",
        api_key="test-secret-key",
        model="model-test",
        timeout=1,
        transport=httpx.MockTransport(handler),
    )


def test_empty_response_is_classified_as_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]}, request=request)

    with pytest.raises(ProviderCallError) as exc:
        _mock_model(handler).invoke([HumanMessage(content="请只输出 OK")])

    assert exc.value.error_code == "empty_response"


@pytest.mark.parametrize(
    ("status_code", "error_code"),
    [
        (401, "authentication_error"),
        (403, "permission_denied"),
        (404, "not_found_or_model_not_found"),
        (429, "rate_limited"),
        (500, "server_error"),
    ],
)
def test_http_errors_are_classified(status_code: int, error_code: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": {"code": "redacted"}}, request=request)

    with pytest.raises(ProviderCallError) as exc:
        _mock_model(handler).invoke([HumanMessage(content="请只输出 OK")])

    assert exc.value.status_code == status_code
    assert exc.value.error_code == error_code


def test_timeout_is_classified() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    with pytest.raises(ProviderCallError) as exc:
        _mock_model(handler).invoke([HumanMessage(content="请只输出 OK")])

    assert exc.value.error_code == "timeout"


def test_response_parse_error_is_classified() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json", request=request)

    with pytest.raises(ProviderCallError) as exc:
        _mock_model(handler).invoke([HumanMessage(content="请只输出 OK")])

    assert exc.value.error_code == "response_parse_error"


def test_provider_smoke_result_schema_and_secret_redaction(monkeypatch, tmp_path: Path) -> None:
    from backend.scripts import smoke_llm_providers as smoke

    monkeypatch.setenv("BAILIAN_ENABLED", "true")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-bailian-key")
    monkeypatch.setattr(smoke, "RESULT_PATH", tmp_path / "provider_smoke_results.json")
    monkeypatch.setattr(smoke, "get_chat_model", lambda **kwargs: FakeRealModel())

    result = smoke.run_smoke("bailian", 2, require_real=True)
    smoke.write_result(result)
    payload = json.loads((tmp_path / "provider_smoke_results.json").read_text(encoding="utf-8"))
    serialized = json.dumps(payload, ensure_ascii=False)

    assert payload["providers"]["bailian"]["status"] == "real_success"
    assert payload["providers"]["bailian"]["attempted"] == 2
    assert payload["providers"]["bailian"]["fallback_count"] == 0
    assert payload["providers"]["bailian"]["records"][0]["response_sha256"]
    assert "test-bailian-key" not in serialized
    assert "Authorization" not in serialized
    assert "请只输出 OK" not in serialized
