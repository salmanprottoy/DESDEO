"""Phase 2 why-questions: the model may write the reason, and the server checks it against reason facts.

Fixture as in ``test_why_questions.py``: WQCity improve until 6.28, WQBorder keep, RFish impair until 4.04,
CityTax keep; solution 1 from NIMBUS, solution 2 from STOM (CityTax got worse there although kept).
"""

import pytest

from desdeo.api.grounded_chat import (
    AnswerClaim,
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
    build_prompt,
)
from tests.test_why_questions import _context

S0 = "state-1-solution-0"
S1 = "state-1-solution-1"


def _profile() -> ModelProfile:
    return ModelProfile(profile_id="test", label="Test", provider="test", model_id="test-1", capabilities=[])


class _Client:
    def __init__(self, *answers: GroundedAnswer):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def generate(self, *, prompt: str, profile: ModelProfile) -> ModelGeneration:
        del profile
        self.prompts.append(prompt)
        return ModelGeneration(answer=self.answers.pop(0), latency_ms=1)


class _NoCall:
    def generate(self, **_: object) -> ModelGeneration:
        raise AssertionError("refused why-questions must not reach the model")


def _answer(text: str, ids: list[str], *, claim_type: str = "preference_attribution", role: str = "attribution"):
    claim = AnswerClaim(text=text, claim_type=claim_type, role=role, evidence_ids=ids)
    return GroundedAnswer(answer="ignored", claims=[claim], uncertainty="none", follow_up_questions=[])


def _ask(client, message: str, *, focus: int = 0):
    service = GroundedChatService(client, mode="prose", model_reasons=True)
    return service.respond(message, context=_context(), profile=_profile(), focus_solution_index=focus)


def test_a_reason_that_matches_the_evidence_is_shown_verbatim() -> None:
    """Prose mode shows the model's because-sentence when it agrees with the cited reason fact."""
    text = "RFish got worse, from 5.04 to 4.04, because you allowed it to get worse, but not past 4.04."
    client = _Client(_answer(text, [f"{S0}-attribution-f_3"]))

    outcome = _ask(client, "Why did RFish get worse in solution 1?")

    assert (outcome.status, outcome.answer.answer) == ("verified", text)
    assert "binding_bound" in client.prompts[0] and "Only the NIMBUS solution enforces" in client.prompts[0]


@pytest.mark.parametrize(
    ("question", "focus", "text", "ids", "rule"),
    [
        (
            "Why did RFish get worse?",
            0,
            "RFish improved because you allowed it to get worse.",
            [f"{S0}-attribution-f_3"],
            "states a change",
        ),
        (
            "Why did RFish get worse?",
            0,
            "RFish got worse because you asked it to stay as it is.",
            [f"{S0}-attribution-f_3"],
            "states a classification",
        ),
        (
            "Why did CityTax get worse in solution 2?",
            1,
            "CityTax got worse because you allowed it to.",
            [f"{S1}-attribution-f_4"],
            "cannot be attributed to your classification",
        ),
        (
            "Why didn't CityTax get better in solution 2?",
            1,
            "CityTax was held at its limit, so it could not get better.",
            [f"{S1}-attribution-f_4"],
            "Guarantee wording",
        ),
        (
            "Why did RFish get worse?",
            0,
            "RFish got worse because WQCity improved.",
            [f"{S0}-attribution-f_3", f"{S0}-attribution-f_1"],
            "because of another objective",
        ),
        (
            "Why did RFish get worse?",
            0,
            "RFish got worse because the river got cleaner.",
            [f"{S0}-attribution-f_3"],
            "real-world causes",
        ),
        (
            "Why did RFish get worse?",
            0,
            "RFish always gets worse because you allowed it to get worse.",
            [f"{S0}-attribution-f_3"],
            "absolute words",
        ),
        (
            "Why can't WQCity improve without RFish getting worse?",
            0,
            "WQCity cannot improve without RFish getting worse because of your classification.",
            [f"{S0}-attribution-f_1", f"{S0}-attribution-f_3"],
            "Pareto check",
        ),
        (
            "Why did WQCity not reach my aspiration?",
            0,
            "WQCity fell short of your aspiration because you asked it to improve until 6.28.",
            [f"{S0}-attribution-f_1"],
            "unreached aspiration",
        ),
        (
            "Why did RFish get worse?",
            0,
            "RFish got worse because you allowed CityTax to get worse.",
            [f"{S0}-attribution-f_3"],
            "because of another objective",
        ),
    ],
)
def test_wrong_reasons_are_dropped_and_the_server_reason_is_shown(
    question: str, focus: int, text: str, ids: list[str], rule: str
) -> None:
    """Each faulty because-sentence is removed for its specific rule; the server's reason replaces it."""
    client = _Client(_answer(text, ids), _answer(text, ids))

    outcome = _ask(client, question, focus=focus)

    assert outcome.status == "fallback"
    assert any(rule in reason for reason in outcome.verifier_reasons), outcome.verifier_reasons
    assert text not in outcome.answer.answer
    assert outcome.answer.claims and all(
        claim.role in {"attribution", "fact", "interpretation"} for claim in outcome.answer.claims
    )


def test_stom_reason_without_the_classification_is_accepted() -> None:
    """For STOM the allowed reason is the subproblem, stated without a guarantee."""
    text = (
        "CityTax got worse, from -3.32 to -3.89, although you asked it to stay as it is; STOM uses your "
        "classification as a target, not as limits."
    )
    outcome = _ask(
        _Client(_answer(text, [f"{S1}-attribution-f_4", f"{S1}-scalarization"])),
        "Why did CityTax get worse in solution 2?",
        focus=1,
    )

    assert (outcome.status, outcome.answer.answer) == ("verified", text)


def test_a_because_sentence_needs_the_attribution_role() -> None:
    """Outside attribution claims, 'because' is still banned."""
    text = "RFish got worse because you allowed it to get worse."
    client = _Client(
        _answer(text, [f"{S0}-attribution-f_3"], role="fact"), _answer(text, [f"{S0}-attribution-f_3"], role="fact")
    )

    outcome = _ask(client, "Why did RFish get worse?")

    assert outcome.status == "fallback"
    assert "because-claim" in " ".join(outcome.verifier_reasons)


@pytest.mark.parametrize(
    "message",
    [
        "Why does the river get more polluted when the fishery earns more?",
        "What would I need to change for WQBorder to be better?",
        "Why?",
    ],
)
def test_refused_why_questions_never_reach_the_model(message: str) -> None:
    """Refusals are decided before the model in prose mode too."""
    outcome = GroundedChatService(_NoCall(), mode="prose", model_reasons=True).respond(
        message, context=_context(), profile=_profile(), focus_solution_index=0
    )

    assert outcome.status == "abstained"


def test_template_mode_keeps_server_reasons_without_a_model_call() -> None:
    """Template mode never sends a why-question to the model."""
    outcome = GroundedChatService(_NoCall(), mode="template").respond(
        "Why did RFish get worse?", context=_context(), profile=_profile(), focus_solution_index=0
    )

    assert (outcome.status, outcome.reason) == ("verified", "deterministic_attribution")


def test_attribution_prompt_carries_reason_facts_and_rules() -> None:
    """The model sees the reason facts for the asked solution and the attribution role rule."""
    prompt = build_prompt(
        "Why did RFish get worse in solution 1?",
        context=_context(),
        intent="attribution",
        focus_solution_index=0,
        mode="prose",
    )

    assert f"{S0}-attribution-f_3" in prompt and f"{S1}-attribution-f_3" not in prompt
    assert "state-1-pareto-property" in prompt
    assert "only attribution claims may say 'because'" in prompt
