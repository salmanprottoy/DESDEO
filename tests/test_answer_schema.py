"""Per-turn evidence schema for constrained decoding (research note I3)."""

import json
from pathlib import Path

import httpx
import pytest

from desdeo.api.answer_schema import answer_schema
from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.grounded_chat import GroundedAnswer, GroundedChatService, ModelGeneration, ModelProfile
from desdeo.api.grounded_prose import EVIDENCE_SCHEMA_ENV, configured_evidence_schema
from desdeo.api.openai_compatible import OpenAICompatibleClient

_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context
_FACTS = _CONTEXT.facts
_VALUE = next(f for f in _FACTS if f.kind == "objective_value")
_TRADEOFF = next(f for f in _FACTS if f.kind == "tradeoff")


def _answer(*claims: dict) -> dict:
    return {"answer": "x", "claims": list(claims), "uncertainty": "none", "follow_up_questions": []}


def _claim(claim_type: str, role: str, *ids: str) -> dict:
    return {"text": "x", "claim_type": claim_type, "role": role, "evidence_ids": list(ids)}


def _allows(rule: dict, value: object) -> bool:
    return value == rule["const"] if "const" in rule else value in rule["enum"]


def _valid(schema: dict, answer: dict) -> bool:
    """Check an answer against the schema's own variants (only the keywords ``answer_schema`` uses)."""
    uncertainty = schema["properties"]["uncertainty"]["enum"]
    if set(answer) != set(schema["required"]) or answer["uncertainty"] not in uncertainty:
        return False
    variants = schema["properties"]["claims"]["items"]["anyOf"]
    for claim in answer["claims"]:
        if not any(
            set(claim) == set(variant["required"])
            and _allows(variant["properties"]["claim_type"], claim["claim_type"])
            and _allows(variant["properties"]["role"], claim["role"])
            and all(i in variant["properties"]["evidence_ids"]["items"]["enum"] for i in claim["evidence_ids"])
            for variant in variants
        ):
            return False
    return True


def test_schema_accepts_well_formed_claims() -> None:
    """A fact claim citing its own kind, and an interpretation mixing kinds, are allowed."""
    schema = answer_schema(_FACTS)
    assert _valid(schema, _answer(_claim("objective_value", "fact", _VALUE.evidence_id)))
    mixed = _claim("tradeoff", "interpretation", _TRADEOFF.evidence_id, _VALUE.evidence_id)
    assert _valid(schema, _answer(mixed))
    assert _valid(schema, {"answer": "", "claims": [], "uncertainty": "insufficient", "follow_up_questions": []})


@pytest.mark.parametrize(
    "claim",
    [
        # The most common removal in the v5 Roihu runs: a fact claim whose type is not the cited fact's kind.
        _claim("objective_value", "fact", _TRADEOFF.evidence_id),
        _claim("tradeoff", "fact", _TRADEOFF.evidence_id, _VALUE.evidence_id),
        # Ids that are not in the prompt.
        _claim("objective_value", "fact", "state-1-solution-9-objective-f_1"),
        # Attribution claims where the server writes the reasons.
        _claim("objective_value", "attribution", _VALUE.evidence_id),
        # A claim type with no evidence of that kind in the prompt.
        _claim("variable_value", "interpretation", _VALUE.evidence_id),
    ],
)
def test_schema_rules_out_the_rejections_seen_on_roihu(claim: dict) -> None:
    """Claims the verifier would remove for their structure cannot be generated."""
    assert not _valid(answer_schema([f for f in _FACTS if f.kind != "variable_value"]), _answer(claim))


def test_attribution_is_allowed_only_when_models_write_reasons() -> None:
    """With model-written why-answers on, attribution claims are possible again."""
    claim = _claim("objective_value", "attribution", _VALUE.evidence_id)
    assert _valid(answer_schema(_FACTS, allow_attribution=True), _answer(claim))


def test_no_evidence_means_no_turn_schema() -> None:
    """Without prompt evidence the static schema is kept."""
    assert answer_schema([]) is None


def test_every_server_rendered_benchmark_answer_fits_the_schema() -> None:
    """The schema never forbids what the server itself would say from the same evidence."""
    schema = answer_schema(_FACTS)
    service = GroundedChatService(client=None, mode="template")
    benchmark = BenchmarkFile.model_validate_json(
        (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(
            encoding="utf-8"
        )
    )
    checked = 0
    for case in benchmark.cases:
        outcome = service.respond(case.question, context=_CONTEXT, profile=None, focus_solution_index=0)
        if outcome.answer.claims and all(claim.role != "attribution" for claim in outcome.answer.claims):
            assert _valid(schema, outcome.answer.model_dump(mode="json")), case.case_id
            checked += 1
    assert checked >= 10


class _SchemaClient:
    supports_answer_schema = True

    def __init__(self) -> None:
        self.schemas: list[dict | None] = []

    def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None) -> ModelGeneration:
        self.schemas.append(answer_schema)
        return ModelGeneration(
            answer=GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[]),
            latency_ms=1,
        )


def _profile() -> ModelProfile:
    return ModelProfile(
        profile_id="local:test", label="Test", provider="local", model_id="test", capabilities=["structured_output"]
    )


@pytest.mark.parametrize(("enabled", "expected"), [(True, True), (False, False)])
def test_service_sends_the_schema_only_when_enabled(enabled: bool, expected: bool) -> None:
    """When on, the prompt's evidence defines the schema; when off, the client gets none."""
    client = _SchemaClient()
    GroundedChatService(client=client, evidence_schema=enabled).respond(
        "What is WQCity in solution 1?", context=_CONTEXT, profile=_profile(), focus_solution_index=0
    )
    assert client.schemas
    assert all((schema is not None) == expected for schema in client.schemas)
    if expected:
        ids = json.dumps(client.schemas[0])
        assert _VALUE.evidence_id in ids


@pytest.mark.parametrize(
    ("value", "expected"), [(None, True), ("1", True), ("", True), ("0", False), ("false", False), ("off", False)]
)
def test_evidence_schema_is_on_unless_the_server_turns_it_off(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    """On by default since the v6 Roihu runs; XNIMBUS_CHAT_EVIDENCE_SCHEMA=0 restores the static schema."""
    if value is None:
        monkeypatch.delenv(EVIDENCE_SCHEMA_ENV, raising=False)
    else:
        monkeypatch.setenv(EVIDENCE_SCHEMA_ENV, value)
    assert configured_evidence_schema() is expected


def test_openai_compatible_client_puts_the_turn_schema_in_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """The vLLM request carries the per-turn schema as the strict json_schema response format."""
    captured: dict[str, object] = {}
    content = json.dumps({"answer": "", "claims": [], "uncertainty": "insufficient", "follow_up_questions": []})
    response = httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", "http://localhost:8000/v1/chat/completions"),
    )

    def fake_post(*args: object, **kwargs: object) -> httpx.Response:
        captured.update(kwargs)
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
    profile = _profile().model_copy(update={"decoding_parameters": {"response_format": "json_schema"}})
    schema = answer_schema(_FACTS)
    OpenAICompatibleClient(api_key="x", base_url="http://localhost:8000/v1").generate(
        prompt="Evidence JSON: []", profile=profile, answer_schema=schema
    )
    assert captured["json"]["response_format"]["json_schema"]["schema"] == schema  # type: ignore[index]
