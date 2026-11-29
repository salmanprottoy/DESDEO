"""Why-answer sentences that real models wrote in the v5 prose run on CSC Roihu (job 3555721).

A manual audit found each of them wrong, although the Phase 2 verifier showed them
(``docs/experiments/2026-11-29-xnimbus-chat-v5-prose-roihu-benchmark.md``). Each is replayed here with the
role and citations the model gave it, against the v5 benchmark context.
"""

from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.grounded_chat import (
    AnswerClaim,
    GroundedAnswer,
    GroundedChatService,
    ModelGeneration,
    ModelProfile,
    build_prompt,
    verify_grounded_answer,
)

_BENCHMARK = Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v5.json"
S0, S1 = "state-1-solution-0", "state-1-solution-1"
WHY = {
    "why-01": "Why did RFish get worse in solution 1?",
    "why-02": "Why did WQCity improve?",
    "why-03": "Why did CityTax get worse in solution 2?",
    "why-05": "Why are there two solutions for the same preference?",
    "why-06": "Why is WQBorder better in solution 2 than in solution 1?",
    "why-07": "Is RFish worse because of WQCity?",
    "why-13": "Why is RFish at 4.04 in solution 1?",
    "why-14": "Why didn't WQCity reach my aspiration?",
    "why-15": "Why is RFish at 3.44 in solution 2?",
}


def _context():
    return BenchmarkFile.model_validate_json(_BENCHMARK.read_text(encoding="utf-8")).context


def _claim(text: str, claim_type: str, role: str, ids: list[str]) -> AnswerClaim:
    return AnswerClaim(text=text, claim_type=claim_type, role=role, evidence_ids=ids)


AUDITED = [
    (
        "why-01",
        "The classification was impair until for RFish because the bound was reached.",
        "binding_bound",
        "attribution",
        ["state-1-classification", f"{S0}-bound-f_3"],
    ),
    (
        "why-01",
        "Because you classified WQCity to be 'improved until a level', the solver had to increase WQCity, "
        "which forced RFish down.",
        "preference_attribution",
        "attribution",
        [f"{S0}-attribution-f_1", f"{S0}-attribution-f_3"],
    ),
    (
        "why-01",
        "This trade-off is confirmed by the Pareto property: since both objectives are maximized, improving "
        "one requires worsening the other.",
        "pareto_property",
        "fact",
        ["state-1-pareto-property"],
    ),
    (
        "why-02",
        "This improvement was possible because the method allowed WQCity to get better while forcing RFish "
        "to get worse.",
        "preference_attribution",
        "attribution",
        [f"{S0}-attribution-f_1"],
    ),
    (
        "why-03",
        "The decision maker allowed CityTax to get worse.",
        "classification",
        "fact",
        ["state-1-classification"],
    ),
    (
        "why-03",
        "This happened because the solver was trying to improve WQCity while RFish was set to be impaired.",
        "preference_attribution",
        "attribution",
        [f"{S1}-attribution-f_1", f"{S1}-attribution-f_3"],
    ),
    (
        "why-05",
        "The classification for RFish changed from impair until a level to keep.",
        "preference_change",
        "fact",
        ["experiment-state-1-preference-change"],
    ),
    (
        "why-05",
        "The classification for RFish changed from impair until a level to keep, which allowed RFish to get worse.",
        "preference_change",
        "attribution",
        ["experiment-state-1-preference-change"],
    ),
    (
        "why-06",
        "WQBorder improved in solution 2 because the classification for WQBorder was set to 'keep'.",
        "preference_attribution",
        "attribution",
        [f"{S1}-attribution-f_2", "state-1-classification"],
    ),
    (
        "why-06",
        "The classification allowed WQBorder to get better in the subproblem that produced solution 2.",
        "preference_change",
        "attribution",
        ["experiment-state-1-preference-change"],
    ),
    (
        "why-06",
        "The classification allowed WQBorder to get better in the subproblem that produced solution 2 "
        "because the classification was to keep WQBorder.",
        "preference_attribution",
        "attribution",
        [f"{S1}-attribution-f_2", "experiment-state-1-preference-change"],
    ),
    (
        "why-06",
        "In contrast, solution 1 used the NIMBUS method, which enforces the 'keep' classification as a "
        "strict limit that prevented the value from rising.",
        "scalarization_identity",
        "attribution",
        [f"{S0}-scalarization"],
    ),
    (
        "why-07",
        "The trade-off rate shows that improving WQCity by one unit would worsen RFish by about 20.7 units locally.",
        "tradeoff",
        "interpretation",
        [f"{S0}-tradeoff-row-f_3-column-f_1"],
    ),
    (
        "why-13",
        "The value of RFish in solution 1 is near its nadir.",
        "problem_context",
        "interpretation",
        ["state-1-problem-context"],
    ),
    (
        "why-14",
        "The solver enforced this limit strictly, so improving WQCity would have required worsening RFish below 4.04.",
        "preference_attribution",
        "attribution",
        [f"{S0}-attribution-f_1", f"{S0}-attribution-f_3"],
    ),
    # Found on a second reading, when the new rules were replayed on the run: in solution 2 (STOM) RFish went
    # past its 4.04 limit, so the classification did not allow that change.
    (
        "why-15",
        "The classification allowed RFish to get worse in the subproblem that produced solution 2.",
        "preference_attribution",
        "attribution",
        [f"{S1}-attribution-f_3"],
    ),
    (
        "why-15",
        "Your classification for RFish was 'impair until a level' with a limit of 4.04, which allowed the value to "
        "decrease.",
        "preference_attribution",
        "attribution",
        [f"{S1}-attribution-f_3", "state-1-classification"],
    ),
    (
        "why-15",
        "The final value of 3.44 is still above your limit of 4.04, so the constraint was not active.",
        "preference_attribution",
        "interpretation",
        [f"{S1}-attribution-f_3", "state-1-classification"],
    ),
]


# A correct reason for each question; it must stay when the wrong sentence next to it is dropped.
ANCHOR = {
    "why-01": (
        "RFish got worse, from 5.04 to 4.04, because you allowed it to get worse, but not past 4.04.",
        "preference_attribution",
        [f"{S0}-attribution-f_3"],
    ),
    "why-02": (
        "WQCity got better because you asked it to improve.",
        "preference_attribution",
        [f"{S0}-attribution-f_1"],
    ),
    "why-03": (
        "CityTax got worse, from -3.32 to -3.89, although you asked it to stay as it is; STOM uses your "
        "classification as a target, not as limits.",
        "preference_attribution",
        [f"{S1}-attribution-f_4", f"{S1}-scalarization"],
    ),
    "why-05": (
        "Solution 2 comes from STOM, which uses your classification as a target, not as limits.",
        "scalarization_identity",
        [f"{S1}-scalarization"],
    ),
    "why-06": (
        "WQBorder got better in solution 2 although you asked it to stay as it is; STOM uses your "
        "classification as a target, not as limits.",
        "preference_attribution",
        [f"{S1}-attribution-f_2", f"{S1}-scalarization"],
    ),
    "why-07": (
        "RFish got worse because you allowed it to get worse.",
        "preference_attribution",
        [f"{S0}-attribution-f_3"],
    ),
    "why-13": (
        "RFish is at 4.04 in solution 1, right on the limit you set (not past 4.04).",
        "binding_bound",
        [f"{S0}-bound-f_3"],
    ),
    "why-14": (
        "WQCity reached 6.25 in solution 1, short of the 6.28 you asked for.",
        "binding_bound",
        [f"{S0}-bound-f_1"],
    ),
    "why-15": (
        "RFish got worse in solution 2, past the limit you set; STOM uses your classification as a "
        "target, not as limits.",
        "preference_attribution",
        [f"{S1}-attribution-f_3", f"{S1}-scalarization"],
    ),
}


def _verify(case: str, *claims: AnswerClaim):
    answer = GroundedAnswer(answer="", claims=list(claims), uncertainty="none", follow_up_questions=[])
    return verify_grounded_answer(answer, _context(), intent="attribution", question=WHY[case], mode="prose")


def _anchor(case: str) -> AnswerClaim:
    text, claim_type, ids = ANCHOR[case]
    return _claim(text, claim_type, "attribution", ids)


@pytest.mark.parametrize(("case", "text", "claim_type", "role", "ids"), AUDITED, ids=[a[1][:40] for a in AUDITED])
def test_audited_wrong_sentences_are_not_shown(case: str, text: str, claim_type: str, role: str, ids: list[str]):
    """Every wrong sentence from the Roihu prose run is dropped; the correct reason beside it stays."""
    result = _verify(case, _claim(text, claim_type, role, ids), _anchor(case))

    assert result.accepted and result.kept_claim_indices == [1], result


@pytest.mark.parametrize("case", sorted(ANCHOR))
def test_correct_reasons_are_still_shown(case: str) -> None:
    """The stricter rules keep reasons that agree with the evidence."""
    result = _verify(case, _anchor(case))

    assert result.accepted and result.kept_claim_indices == [0], result


def test_a_why_answer_without_a_reason_for_the_asked_objective_is_not_shown() -> None:
    """Guidance alone, or a reason about another objective, does not answer the why-question."""
    context = _context()
    guidance = _claim(
        "You can use the classification sliders to adjust these limits.",
        "classification",
        "guidance",
        ["state-1-classification"],
    )
    other = _claim(
        "WQCity got better because you asked it to improve.",
        "preference_attribution",
        "attribution",
        [f"{S0}-attribution-f_1"],
    )
    for claims in ([guidance], [other, guidance]):
        answer = GroundedAnswer(answer="", claims=claims, uncertainty="none", follow_up_questions=[])
        result = verify_grounded_answer(answer, context, intent="attribution", question=WHY["why-13"], mode="prose")
        assert not result.accepted, claims


def test_why_prompt_has_no_tradeoff_rates() -> None:
    """Trade-off rates are not used in why-answers until their convention is validated."""
    prompt = build_prompt(WHY["why-07"], context=_context(), intent="attribution", focus_solution_index=0, mode="prose")

    assert "tradeoff-row" not in prompt


class _NoCall:
    def generate(self, **_: object) -> ModelGeneration:
        raise AssertionError("why-questions are answered by the server unless model reasons are enabled")


def test_prose_mode_keeps_server_reasons_by_default() -> None:
    """Model-written reasons are opt-in, so the live chat shows server reasons."""
    profile = ModelProfile(profile_id="t", label="T", provider="test", model_id="t-1", capabilities=[])

    outcome = GroundedChatService(_NoCall(), mode="prose").respond(
        WHY["why-01"], context=_context(), profile=profile, focus_solution_index=0
    )

    assert (outcome.status, outcome.reason) == ("verified", "deterministic_attribution")


def test_every_server_why_answer_passes_the_stricter_checks() -> None:
    """The server's own reasons, the fallback for every rejected model answer, pass the new rules unchanged."""
    benchmark = BenchmarkFile.model_validate_json(_BENCHMARK.read_text(encoding="utf-8"))
    answered = 0
    for case in benchmark.cases:
        if not case.case_id.startswith("why-") or not case.answerable:
            continue
        outcome = GroundedChatService(None).respond(
            case.question, context=benchmark.context, profile=None, focus_solution_index=case.focus_solution_index
        )
        result = verify_grounded_answer(
            outcome.answer, benchmark.context, intent="attribution", question=case.question, mode="prose"
        )
        assert result.accepted and len(result.kept_claim_indices) == len(outcome.answer.claims), case.case_id
        answered += 1
    assert answered == 12
