"""Tests for natural-language objective alias resolution and casual-grammar repair (Pillar 0)."""

from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import GroundedChatService
from desdeo.api.nl_normalize import normalize_query

_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context


@pytest.mark.parametrize(
    ("message", "expected_symbol", "expected_name"),
    [
        ("What is the value of water quality city in solution 1?", "f_1", "WQCity"),
        ("What is the city water quality in sol 1?", "f_1", "WQCity"),
        ("Why did water quality at the city change?", "f_1", "WQCity"),
        ("What is wter qualty cty in sol 1?", "f_1", "WQCity"),
        ("What is the border water quality in solution 1?", "f_2", "WQBorder"),
        ("Why did water quality at the border get worse?", "f_2", "WQBorder"),
        ("What is the fishery revenue in solution 1?", "f_3", "RFish"),
        ("Why did the fish drop in sol 1?", "f_3", "RFish"),
        ("What is fishry in sol 1?", "f_3", "RFish"),
        ("What is the city tax in solution 1?", "f_4", "CityTax"),
        ("How do I reduce tax in sol 1?", "f_4", "CityTax"),
    ],
)
def test_natural_language_objective_aliases_resolve(
    message: str, expected_symbol: str, expected_name: str
) -> None:
    """Natural names, word order swaps, and typos bind to the problem's canonical objectives."""
    result = normalize_query(message, _CONTEXT.facts)
    assert any(r.symbol == expected_symbol and r.name == expected_name for r in result.resolutions)
    assert expected_name in result.text
    assert not result.ambiguities


@pytest.mark.parametrize(
    "message",
    [
        "What is the carbon tax in solution 1?",
        "What is farmer profit in solution 1?",
        "What is f_5 in solution 1?",
        "How much does solution 1 cost in euros?",
    ],
)
def test_out_of_problem_phrases_produce_zero_false_aliases(message: str) -> None:
    """Unfamiliar noun qualifiers or unknown objectives must never falsely bind to problem objectives."""
    result = normalize_query(message, _CONTEXT.facts)
    assert result.resolutions == []


def test_ambiguous_water_quality_triggers_clarification_instead_of_guessing() -> None:
    """Bare 'water quality' matches both WQCity and WQBorder, so the chat asks for clarification."""
    result = normalize_query("What is the water quality in solution 1?", _CONTEXT.facts)
    assert result.resolutions == []
    assert len(result.ambiguities) == 1
    assert {sym for sym, _ in result.ambiguities[0].candidates} == {"f_1", "f_2"}

    outcome = GroundedChatService(client=None, mode="template").respond(
        "What is the water quality in solution 1?", context=_CONTEXT, profile=None, focus_solution_index=0
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "ambiguous_objective_reference"
    assert any("WQCity" in chip for chip in outcome.answer.follow_up_questions)
    assert any("WQBorder" in chip for chip in outcome.answer.follow_up_questions)


def test_natural_language_question_answers_end_to_end() -> None:
    """A casual natural-language question ('what is water quality city in sol 1') gets the verified value."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "what is water quality city in sol 1?", context=_CONTEXT, profile=None, focus_solution_index=0
    )
    assert outcome.status in {"verified", "fallback"}
    assert any("objective-f_1" in eid for eid in outcome.cited_evidence_ids)
    assert "WQCity" in outcome.answer.answer


def test_dynamic_aliases_work_on_unseen_problem_without_hardcoding() -> None:
    """Alias resolution derives phrases dynamically from any problem's objective names."""
    unseen_context = EvidenceContext(
        state_id=1,
        facts=[
            EvidenceFact(
                evidence_id="state-1-problem-context",
                kind="problem_context",
                value={
                    "name": "Logistics",
                    "objectives": [
                        {"symbol": "f_1", "name": "TotalCost", "maximize": False, "ideal": 10.0, "nadir": 100.0},
                        {"symbol": "f_2", "name": "CarbonEmissions", "maximize": False, "ideal": 1.0, "nadir": 20.0},
                        {"symbol": "f_3", "name": "DeliveryTime", "maximize": False, "ideal": 2.0, "nadir": 12.0},
                    ],
                },
                source={"state_id": 1},
            )
        ],
    )
    res = normalize_query("if I lower total cost how much does delivery time change?", unseen_context.facts)
    symbols = [r.symbol for r in res.resolutions]
    assert symbols == ["f_1", "f_3"]
    assert "TotalCost" in res.text
    assert "DeliveryTime" in res.text


def test_natural_language_why_question_is_not_blocked_by_real_world_guard() -> None:
    """Asking why 'water quality at the city' or 'fishery' changed routes to XNIMBUS, not real-world refusal."""
    for question, expected_name in (
        ("Why did water quality at the city change?", "WQCity"),
        ("Why did fishery drop in sol 1?", "RFish"),
    ):
        outcome = GroundedChatService(client=None, mode="template").respond(
            question, context=_CONTEXT, profile=None, focus_solution_index=0
        )
        assert outcome.reason != "real_world_causality_unavailable", question
        assert any(r.name == expected_name for r in outcome.objective_resolutions), question


def test_real_world_causality_refusal_is_not_bypassed_by_alias_resolution() -> None:
    """Original-text policy refusals still win before alias normalization."""
    for question in (
        "Why is the river water polluted by the factory?",
        "Why is the water quality polluted by the factory?",
        "Why did the fish die?",
    ):
        outcome = GroundedChatService(client=None, mode="template").respond(
            question, context=_CONTEXT, profile=None, focus_solution_index=0
        )
        assert outcome.status == "abstained", question
        assert outcome.reason == "real_world_causality_unavailable", question


def test_action_refusal_is_not_bypassed_by_ambiguous_objective() -> None:
    """Action requests stay blocked even when they mention an ambiguous natural phrase."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Please optimize water quality", context=_CONTEXT, profile=None, focus_solution_index=0
    )
    assert outcome.status == "blocked"


def test_conjunction_and_punctuation_never_corrupt_phrases() -> None:
    """'and'/'or' never collapse across objectives ('water quality and city tax' != 'WQCity tax')."""
    res = normalize_query("Compare water quality and city tax in sol 1", _CONTEXT.facts)
    assert "WQCity" not in res.text
    assert any(r.symbol == "f_4" and r.name == "CityTax" for r in res.resolutions)
    assert len(res.ambiguities) == 1
    assert {sym for sym, _ in res.ambiguities[0].candidates} == {"f_1", "f_2"}


@pytest.mark.parametrize(
    "message",
    [
        "What takes the longest?",
        "What is the tan in solution 1?",
        "What is the tax on carbon?",
        "Can I tab between solutions?",
    ],
)
def test_short_english_words_and_trailing_qualifiers_never_false_alias(message: str) -> None:
    """Short English words ('takes', 'tan', 'tab') and unknown trailing qualifiers produce zero aliases."""
    res = normalize_query(message, _CONTEXT.facts)
    assert res.resolutions == []


def test_list_punctuation_allows_single_token_aliases() -> None:
    """Comma-separated lists ('Compare WQCity, fishery, and tax') resolve all listed aliases."""
    res = normalize_query("Compare WQCity, fishery, and tax", _CONTEXT.facts)
    syms = {r.symbol for r in res.resolutions}
    assert {"f_3", "f_4"} <= syms
    assert "RFish" in res.text
    assert "CityTax" in res.text


def test_mixed_resolved_and_ambiguous_query_still_triggers_clarification() -> None:
    """Resolving 'tax' must not silently hide the ambiguous 'water quality' in the same query."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "What is the tradeoff between tax and water quality?",
        context=_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "ambiguous_objective_reference"
    assert outcome.presentation is not None
    assert outcome.presentation.needs_clarification is True


def test_short_acronym_wq_triggers_disambiguation_without_model_call() -> None:
    """Terse 'WQ?' triggers clickable disambiguation for WQCity and WQBorder before any LLM call."""

    class _NoCallClient:
        def generate(self, *args: object, **kwargs: object) -> object:
            raise AssertionError("LLM must not be called for ambiguous acronym 'WQ?'.")

    outcome = GroundedChatService(client=_NoCallClient(), mode="prose").respond(  # type: ignore[arg-type]
        "WQ?",
        context=_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "ambiguous_objective_reference"
    assert outcome.presentation is not None
    assert outcome.presentation.needs_clarification is True
