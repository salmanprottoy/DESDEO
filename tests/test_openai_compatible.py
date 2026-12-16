"""Tests for OpenAI-compatible local and hosted chat adapters."""

import httpx
import pytest

from desdeo.api.grounded_chat import ModelProfile
from desdeo.api.openai_compatible import OpenAICompatibleClient


def test_openai_compatible_client_forwards_configured_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thinking models can reserve output tokens for the required final JSON answer."""
    captured: dict[str, object] = {}
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"answer":"f_1 is 1.0.","claims":'
                            '[{"text":"f_1 is 1.0.","claim_type":"objective_value",'
                            '"evidence_ids":["f1"]}],"uncertainty":"none","follow_up_questions":[]}'
                        )
                    }
                }
            ]
        },
        request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"),
    )

    def fake_post(*args: object, **kwargs: object) -> httpx.Response:
        captured.update(kwargs)
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
    profile = ModelProfile(
        profile_id="local:qwen3.5:9b",
        label="Qwen",
        provider="local",
        model_id="qwen3.5:9b",
        capabilities=["structured_output"],
        decoding_parameters={
            "temperature": 0,
            "max_tokens": 800,
            "response_format": "json_schema",
            "reasoning_effort": "none",
        },
    )

    OpenAICompatibleClient(api_key="ollama", base_url="http://localhost:11434/v1").generate(
        prompt="Evidence JSON: []",
        profile=profile,
    )

    assert captured["json"]["reasoning_effort"] == "none"  # type: ignore[index]


def test_openai_compatible_client_disables_thinking_through_chat_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vLLM server switches thinking off through chat-template arguments, not reasoning_effort."""
    captured: dict[str, object] = {}
    response = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": '{"answer":"No.","claims":[],"uncertainty":"insufficient","follow_up_questions":[]}'
                    }
                }
            ]
        },
        request=httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions"),
    )

    def fake_post(*args: object, **kwargs: object) -> httpx.Response:
        captured.update(kwargs)
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
    profile = ModelProfile(
        profile_id="local:qwen3.5-9b",
        label="Qwen",
        provider="local",
        model_id="qwen3.5-9b",
        capabilities=["structured_output"],
        decoding_parameters={
            "temperature": 0,
            "max_tokens": 800,
            "response_format": "json_schema",
            "enable_thinking": False,
        },
    )

    OpenAICompatibleClient(api_key="token", base_url="http://127.0.0.1:8000/v1").generate(
        prompt="Evidence JSON: []",
        profile=profile,
    )

    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}  # type: ignore[index]
    assert "reasoning_effort" not in captured["json"]  # type: ignore[operator]
    assert "enable_thinking" not in captured["json"]  # type: ignore[operator]


def test_openai_compatible_client_downgrades_schema_on_http_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a provider rejects a dynamic answer_schema with HTTP 400, retry with the static schema."""
    sent_schemas: list[dict[str, object]] = []
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    bad = httpx.Response(400, json={"error": "unsupported anyOf"}, request=req)
    ok = httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"answer":"CityTax is -3.3.","claims":'
                            '[{"text":"CityTax is -3.3.","claim_type":"objective_value",'
                            '"evidence_ids":["f4"]}],"uncertainty":"none","follow_up_questions":[]}'
                        )
                    }
                }
            ]
        },
        request=req,
    )

    def fake_post(*args: object, **kwargs: object) -> httpx.Response:
        sent_schemas.append(kwargs["json"]["response_format"])  # type: ignore[index,arg-type]
        return bad if len(sent_schemas) == 1 else ok

    monkeypatch.setattr(httpx, "post", fake_post)
    profile = ModelProfile(
        profile_id="local:gemma4:12b",
        label="Gemma",
        provider="local",
        model_id="gemma4:12b",
        capabilities=["structured_output"],
        decoding_parameters={"temperature": 0, "max_tokens": 800, "response_format": "json_schema"},
    )

    generation = OpenAICompatibleClient(api_key="ollama", base_url="http://localhost:11434/v1").generate(
        prompt="Evidence JSON: []",
        profile=profile,
        answer_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )

    assert len(sent_schemas) == 2
    assert generation.answer.answer == "CityTax is -3.3."
