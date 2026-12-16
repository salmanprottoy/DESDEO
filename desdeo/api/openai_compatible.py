"""OpenAI-compatible adapter used by local, OpenAI, DeepSeek, and Groq profiles."""

import json
import logging
from http import HTTPStatus
from time import perf_counter
from typing import Any

import httpx
from pydantic import ValidationError

from desdeo.api.grounded_chat import (
    SYSTEM_INSTRUCTION,
    GroundedAnswer,
    GroundedLLMClient,
    ModelGeneration,
    ModelProfile,
    ProviderResponseError,
)

_logger = logging.getLogger(__name__)


def _format_candidates(
    response_format: str,
    answer_schema: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return ordered response_format payloads from strictest to simplest."""
    if response_format != "json_schema":
        return [{"type": "json_object"}]
    candidates: list[dict[str, Any]] = []
    if answer_schema is not None:
        candidates.append(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "xnimbus_grounded_answer",
                    "strict": True,
                    "schema": answer_schema,
                },
            }
        )
    candidates.append(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "xnimbus_grounded_answer",
                "strict": True,
                "schema": GroundedAnswer.model_json_schema(),
            },
        }
    )
    candidates.append({"type": "json_object"})
    return candidates


class OpenAICompatibleProviderError(ProviderResponseError):
    """Raised when an OpenAI-compatible endpoint returns an invalid response."""


class OpenAICompatibleClient(GroundedLLMClient):
    """Call a server-owned OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float = 30.0,
    ):
        """Create a client from server-side configuration."""
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds

    supports_answer_schema = True
    """Accepts a per-turn ``answer_schema`` (see ``desdeo.api.answer_schema``) for json_schema profiles."""

    def generate(
        self, *, prompt: str, profile: ModelProfile, answer_schema: dict[str, Any] | None = None
    ) -> ModelGeneration:
        """Generate and validate one structured candidate answer."""
        response_format = profile.decoding_parameters.get("response_format", "json_object")
        candidates = _format_candidates(response_format, answer_schema)
        base_payload: dict[str, Any] = {
            "model": profile.model_id,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            "temperature": profile.decoding_parameters.get("temperature", 0),
            "max_tokens": profile.decoding_parameters.get("max_tokens", 800),
        }
        if reasoning_effort := profile.decoding_parameters.get("reasoning_effort"):
            base_payload["reasoning_effort"] = reasoning_effort
        if "enable_thinking" in profile.decoding_parameters:
            base_payload["chat_template_kwargs"] = {
                "enable_thinking": bool(profile.decoding_parameters["enable_thinking"]),
            }
        started = perf_counter()
        try:
            body = self._post_with_format_fallback(base_payload=base_payload, candidates=candidates, profile=profile)
            content = body["choices"][0]["message"]["content"]
            answer = GroundedAnswer.model_validate(json.loads(_require_content(content)))
            usage = body.get("usage")
            return ModelGeneration(
                answer=answer,
                latency_ms=round((perf_counter() - started) * 1000),
                token_usage=usage if isinstance(usage, dict) else {},
            )
        except OpenAICompatibleProviderError:
            raise
        except httpx.TimeoutException as error:
            raise OpenAICompatibleProviderError(f"Provider timed out after {self._timeout:g} seconds.") from error
        except httpx.HTTPStatusError as error:
            raise OpenAICompatibleProviderError(f"Provider returned HTTP {error.response.status_code}.") from error
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise OpenAICompatibleProviderError(
                f"Provider returned malformed structured content: {type(error).__name__}."
            ) from error
        except httpx.HTTPError as error:
            raise OpenAICompatibleProviderError(f"Provider request failed: {type(error).__name__}.") from error
        except ValidationError as error:
            details = "; ".join(
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()[:5]
            )
            raise OpenAICompatibleProviderError(f"Provider returned an invalid grounded answer: {details}") from error

    def _post_with_format_fallback(
        self,
        *,
        base_payload: dict[str, Any],
        candidates: list[dict[str, Any]],
        profile: ModelProfile,
    ) -> dict[str, Any]:
        for idx, format_payload in enumerate(candidates):
            payload = {**base_payload, "response_format": format_payload}
            response = httpx.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self._timeout,
            )
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as error:
                if error.response.status_code == HTTPStatus.BAD_REQUEST and idx + 1 < len(candidates):
                    _logger.warning(
                        "Provider returned HTTP 400 for model=%s (%s); retrying simpler response_format.",
                        profile.model_id,
                        error.response.text[:240],
                    )
                    continue
                raise
            return response.json()
        raise OpenAICompatibleProviderError("Provider returned no response body.")


def _require_content(content: object) -> str:
    """Return non-empty provider content or raise a normalized provider error."""
    if not isinstance(content, str) or not content:
        raise OpenAICompatibleProviderError("Provider returned empty structured content.")
    return content
