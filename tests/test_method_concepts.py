"""Server-written answers about the method and its terms, and Question Bank coverage (research note I7)."""

import json
from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile, evaluate_case
from desdeo.api.grounded_chat import (
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
)

_DATA = Path(__file__).resolve().parents[1] / "datasets"
_CONTEXT = BenchmarkFile.model_validate_json((_DATA / "xnimbus_chat_benchmark_v6.json").read_text("utf-8")).context
_PROFILE = ModelProfile(profile_id="t", label="T", provider="local", model_id="t", capabilities=[])


class _Abstaining:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, *, prompt: str, profile: ModelProfile, answer_schema: dict | None = None) -> ModelGeneration:
        del prompt, profile, answer_schema
        self.calls += 1
        answer = GroundedAnswer(answer="", claims=[], uncertainty="insufficient", follow_up_questions=[])
        return ModelGeneration(answer=answer, latency_ms=1)


def _respond(question: str, client: _Abstaining | None = None):
    service = GroundedChatService(client=client or _Abstaining(), mode="prose")
    return service.respond(question, context=_CONTEXT, profile=_PROFILE, focus_solution_index=0)


@pytest.mark.parametrize(
    ("question", "concept", "kind"),
    [
        ("How does NIMBUS work?", "method", "classification"),
        ("How does XNIMBUS compute the solutions?", "method", "classification"),
        ("What does impair until mean?", "classification", "classification"),
        ("What is an aspiration level?", "classification", "classification"),
        ("What is the difference between STOM and NIMBUS?", "subproblems", "scalarization_identity"),
        ("What does Pareto optimal mean?", "pareto", "pareto_property"),
        ("What is a nadir value?", "ideal_nadir", "problem_context"),
        ("What is a trade-off estimate?", "tradeoffs", "explanation_availability"),
    ],
)
def test_method_questions_get_a_server_definition_without_a_model_call(question: str, concept: str, kind: str) -> None:
    """The definition is verified, cites this session's facts of the matching kind, and no model is asked."""
    client = _Abstaining()

    outcome = _respond(question, client)

    assert outcome.status == "verified" and outcome.reason == f"method_concept:{concept}"
    assert outcome.answer.claims[0].claim_type == kind
    facts = {fact.evidence_id: fact for fact in _CONTEXT.facts}
    assert all(facts[evidence_id].kind == kind for evidence_id in outcome.cited_evidence_ids)
    assert client.calls == 0


@pytest.mark.parametrize(
    "question",
    [
        "What are the ideal and nadir values of CityTax?",  # names an objective: asks for values
        "What are the Lagrange multipliers for this solution?",  # names a solution
        "Is this solution Pareto optimal?",  # asks about this solution, not the term
        "How is RFish computed?",
        "What are the ideal and nadir values?",  # values, not the terms
        "What is the trade-off?",
        "What is the classification?",
        "Explain my classification.",  # the session's own preference
        "What does my aspiration level mean?",
        "Explain the classification I gave.",
        "What is the NIMBUS solution?",  # a solution named by its subproblem
        "What is the difference between the NIMBUS and STOM solutions?",
        "How did the method find this result?",
        "Which trade-off estimates are available?",
    ],
)
def test_questions_about_values_are_left_to_the_other_routes(question: str) -> None:
    """A question naming an objective or a solution, or without a definitional cue, gets no definition."""
    assert not str(_respond(question).reason).startswith("method_concept")


@pytest.mark.parametrize(
    "question",
    [
        "How much can I relax CityTax and still keep RFish at 4.04?",
        "How far can WQCity get worse before solution 1 changes?",
        "How much can I relax WQCity without the solution changing?",
    ],
)
def test_how_to_still_be_this_needs_a_new_solve(question: str) -> None:
    """How far a preference can move and keep a solution is not predicted; the DM is told to iterate."""
    outcome = _respond(question)

    assert outcome.status == "abstained" and outcome.reason == "counterfactual_requires_resolve"


def test_definitions_pass_the_verifier_as_displayed_claims() -> None:
    """The supplement's How (global) answers count as supported displayed claims in the evaluation."""
    supplement = BenchmarkFile.model_validate_json((_DATA / "xnimbus_chat_benchmark_v6_qb.json").read_text("utf-8"))
    for case in supplement.to_cases():
        if case.case_id.startswith("qb-how"):
            record = evaluate_case(case, _Abstaining(), _PROFILE, mode="prose")
            assert record.answered and record.displayed_claims_supported, case.case_id
            assert record.displayed_coverage == 1.0, case.case_id


def test_mapping_covers_every_question_exactly_once() -> None:
    """Each v6 and supplement question has one Question Bank category from the listed ones."""
    mapping = json.loads((_DATA / "xnimbus_chat_question_bank.json").read_text("utf-8"))
    ids = {
        case.case_id
        for name in ("xnimbus_chat_benchmark_v6.json", "xnimbus_chat_benchmark_v6_qb.json")
        for case in BenchmarkFile.model_validate_json((_DATA / name).read_text("utf-8")).cases
    }

    assert set(mapping["cases"]) == ids
    assert {entry["question_bank"] for entry in mapping["cases"].values()} <= set(mapping["categories"])


@pytest.mark.parametrize(
    "question",
    [
        "How much did WQCity change without RFish changing?",
        "How much did WQCity improve before RFish changed?",
        "Why did WQCity get worse and still keep RFish?",
        "Can I still keep RFish at 4.04?",
    ],
)
def test_questions_about_observed_results_are_not_refused_as_counterfactuals(question: str) -> None:
    """Past results and plain questions are not "how to still be this" questions."""
    assert _respond(question).reason != "counterfactual_requires_resolve"
