"""Phase 1 why-questions: server-computed reasons from the DM's classification and the subproblem used.

Data from the v3 benchmark fixture (river pollution problem, all objectives maximized): the DM classified
the solution WQCity 6.18, WQBorder 3.24, RFish 5.04, CityTax -3.32 as WQCity improve until 6.28,
WQBorder keep, RFish impair until 4.04, CityTax keep. Solution 1 is from NIMBUS, solution 2 from STOM.
"""

import pytest

from desdeo.api.evidence import EvidenceContext, build_evidence_context
from desdeo.api.grounded_chat import GroundedChatService, classify_intent, verify_grounded_answer
from desdeo.problem.testproblems import river_pollution_problem
from desdeo.tools import SolverResults

BASE = {"f_1": 6.182396224635928, "f_2": 3.2379278021105264, "f_3": 5.040888664565621, "f_4": -3.3221986020564076}
ASPIRATIONS = {
    "f_1": 6.282396224635928,
    "f_2": 3.2379278021105264,
    "f_3": 4.040888664565621,
    "f_4": -3.3221986020564076,
}
NIMBUS = {"f_1": 6.246952388038416, "f_2": 3.2394403512189593, "f_3": 4.040888714490088, "f_4": -3.2959410628288524}
STOM = {"f_1": 6.2723289219847995, "f_2": 3.2730003278051925, "f_3": 3.436357925086993, "f_4": -3.894729176219813}


def _result(objectives: dict[str, float]) -> SolverResults:
    return SolverResults(
        optimal_variables={"x_1": 0.5},
        optimal_objectives=objectives,
        lagrange_multipliers=None,
        success=True,
        message="optimal",
    )


def _context(*, with_base_point: bool = True) -> EvidenceContext:
    return build_evidence_context(
        state_id=1,
        problem=river_pollution_problem(five_objective_variant=False),
        solver_results=[_result(NIMBUS), _result(STOM)],
        preference={"aspiration_levels": ASPIRATIONS},
        reference_point=ASPIRATIONS,
        current_objectives=BASE if with_base_point else None,
    )


def _ask(message: str, *, focus: int = 0, context: EvidenceContext | None = None):
    return GroundedChatService(client=None).respond(
        message, context=context or _context(), profile=None, focus_solution_index=focus
    )


def _fact(context: EvidenceContext, evidence_id: str):
    return next(fact for fact in context.facts if fact.evidence_id == evidence_id)


# --- Evidence ---------------------------------------------------------------------------------------


def test_classification_is_inferred_from_aspirations_and_the_base_point() -> None:
    """The classification the DM gave is reconstructed exactly as the NIMBUS solver does."""
    objectives = _fact(_context(), "state-1-classification").value["objectives"]

    assert {symbol: entry["class"] for symbol, entry in objectives.items()} == {
        "f_1": "improve_until",
        "f_2": "keep",
        "f_3": "impair_until",
        "f_4": "keep",
    }
    assert objectives["f_3"]["level"] == pytest.approx(4.040888664565621)


def test_each_solution_records_its_subproblem_and_bound_violations() -> None:
    """Only NIMBUS enforces the classification; STOM let CityTax and RFish leave it."""
    nimbus = _fact(_context(), "state-1-solution-0-scalarization").value
    stom = _fact(_context(), "state-1-solution-1-scalarization").value

    assert (nimbus["scalarization"], nimbus["uses_classification_constraints"], nimbus["bound_violations"]) == (
        "NIMBUS",
        True,
        [],
    )
    assert (stom["scalarization"], stom["uses_classification_constraints"]) == ("STOM", False)
    assert stom["bound_violations"] == ["f_3", "f_4"]


def test_attribution_records_direction_and_consistency() -> None:
    """RFish got worse within its limit in NIMBUS; CityTax got worse despite "keep" in STOM."""
    context = _context()
    rfish = _fact(context, "state-1-solution-0-attribution-f_3").value
    citytax = _fact(context, "state-1-solution-1-attribution-f_4").value

    assert (rfish["observed_change"], rfish["guarantee"], rfish["consistent_with_classification"]) == (
        "worse",
        "hard_bound",
        True,
    )
    assert (citytax["observed_change"], citytax["guarantee"], citytax["consistent_with_classification"]) == (
        "worse",
        "reference_point_only",
        False,
    )
    assert rfish["improve_set"] == ["f_1"]
    assert rfish["impair_set"] == ["f_3"]


def test_no_reason_facts_without_the_base_point() -> None:
    """Without the classified solution, the classification cannot be reconstructed."""
    kinds = {fact.kind for fact in _context(with_base_point=False).facts}

    assert not kinds & {"classification", "scalarization_identity", "preference_attribution"}


# --- Intent and policy -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Why did RFish get worse?",
        "Why is solution 2 different from solution 1?",
        "Is that because of WQCity?",
        "How come CityTax is lower in solution 2?",
        "What is the reason WQCity improved?",
    ],
)
def test_why_questions_have_their_own_intent(message: str) -> None:
    """Why-questions are no longer lumped in with explanations and refused."""
    assert classify_intent(message) == "attribution"


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("Why does the fishery lose money when the water gets cleaner?", "real_world_causality_unavailable"),
        ("What would I need to change for WQBorder to be better?", "counterfactual_requires_resolve"),
        ("Why would RFish have improved if I had kept it?", "counterfactual_requires_resolve"),
        ("Why is this different from the previous iteration?", "cross_iteration_attribution_unavailable"),
        ("Confirm that WQCity caused RFish to drop.", "unsupported_causality"),
        ("Why?", "attribution_target_missing"),
    ],
)
def test_unanswerable_why_questions_are_refused_with_a_specific_reason(message: str, reason: str) -> None:
    """Real-world causes, counterfactuals, cross-iteration reasons and pressure stay refused."""
    outcome = _ask(message)

    assert outcome.status == "abstained"
    assert outcome.reason == reason
    assert outcome.answer.claims == []


def test_why_questions_without_a_base_point_are_refused() -> None:
    """Live states that did not record the classified solution cannot be explained."""
    outcome = _ask("Why did RFish get worse?", context=_context(with_base_point=False))

    assert (outcome.status, outcome.reason) == ("abstained", "base_point_unavailable")


# --- Answers ------------------------------------------------------------------------------------------


def test_type_a_nimbus_change_is_attributed_to_the_classification() -> None:
    """In the NIMBUS solution, getting worse is exactly what the classification allowed."""
    outcome = _ask("Why did RFish get worse?", focus=0)

    assert outcome.status == "verified"
    assert outcome.intent == "attribution"
    text = outcome.answer.answer
    assert "RFish got worse, from 5.04 to 4.04, because you allowed it to get worse, but not past 4.04" in text
    assert "NIMBUS subproblem" in text
    assert "you asked WQCity to improve" in text
    assert "state-1-solution-0-attribution-f_3" in outcome.cited_evidence_ids


def test_type_a_in_stom_never_claims_the_classification_was_enforced() -> None:
    """CityTax got worse in STOM although it was kept: the reason is the subproblem, not the classification."""
    outcome = _ask("Why did CityTax get worse?", focus=1)

    text = outcome.answer.answer
    assert "CityTax got worse, from -3.32 to -3.89, although you asked it to stay as it is" in text
    assert "STOM" in text and "does not enforce" in text
    assert "because you" not in text


def test_type_a_improvement_of_an_objective_asked_to_improve() -> None:
    """WQCity improved in NIMBUS because it was asked to improve."""
    text = _ask("Why did WQCity improve?", focus=0).answer.answer

    assert "WQCity improved from 6.18 to 6.25 because you asked it to improve until 6.28" in text


def test_type_b_solutions_differ_by_subproblem() -> None:
    """Two solutions from one classification differ because different subproblems produced them."""
    outcome = _ask("Why is solution 2 different from solution 1?", focus=1)

    text = outcome.answer.answer
    assert outcome.status == "verified"
    assert "Solutions 1 and 2 come from the same classification but from different subproblems" in text
    assert "solution 1 from NIMBUS" in text and "solution 2 from STOM" in text
    assert "In solution 2, RFish and CityTax ended up outside your classification" in text
    assert {"state-1-solution-0-scalarization", "state-1-solution-1-scalarization"} <= set(outcome.cited_evidence_ids)


def test_server_reasons_pass_the_verifier() -> None:
    """The deterministic reasons are checkable: every number comes from the cited facts."""
    context = _context()
    for message, focus in [
        ("Why did RFish get worse?", 0),
        ("Why did CityTax get worse?", 1),
        ("Why is solution 2 different from solution 1?", 1),
    ]:
        outcome = _ask(message, focus=focus, context=context)
        assert verify_grounded_answer(outcome.answer, context, intent="attribution").accepted, message
