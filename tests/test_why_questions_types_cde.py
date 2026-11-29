"""Phase 3 why-questions: classification limits (E), the Pareto property (D), and iteration changes (C).

Fixture as in ``test_why_questions.py``.
"""

from pathlib import Path

from desdeo.api.attribution_bounds import build_bound_facts
from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.evidence import build_evidence_context
from desdeo.api.experiment_context import ExperimentStateSnapshot, build_experiment_facts
from desdeo.api.grounded_chat import GroundedChatService, verify_grounded_answer
from desdeo.problem.testproblems import river_pollution_problem
from tests.test_why_questions import ASPIRATIONS, BASE, NIMBUS, STOM, _ask, _context, _fact, _result

# --- Facts --------------------------------------------------------------------------------------------


def test_binding_bounds_come_from_values_for_the_nimbus_solution_only() -> None:
    """RFish sits on its 4.04 limit; WQCity stays short of its 6.28 target; STOM gets no bound facts."""
    context = _context()
    rfish = _fact(context, "state-1-solution-0-bound-f_3").value
    wqcity = _fact(context, "state-1-solution-0-bound-f_1").value
    wqborder = _fact(context, "state-1-solution-0-bound-f_2").value

    assert (rfish["bound_kind"], rfish["binding"]) == ("reservation", True)
    assert (wqcity["bound_kind"], wqcity["binding"], wqcity["aspiration_reached"]) == ("base_value", False, False)
    assert (wqborder["binding"], wqborder["violated"]) == (False, False)
    assert not [fact for fact in context.facts if fact.evidence_id.startswith("state-1-solution-1-bound-")]


def test_pareto_property_holds_when_every_pair_trades_off() -> None:
    """The classified solution, NIMBUS and STOM solutions all trade off against each other."""
    pareto = _fact(_context(), "state-1-pareto-property").value

    assert (pareto["holds"], pareto["pairs_total"], pareto["pairs_with_mixed_change"]) == (True, 3, 3)


def test_pareto_property_fails_when_a_solver_failed() -> None:
    """A failed solve gives no Pareto guarantee, so type D answers are not given."""
    failed = _result(NIMBUS).model_copy(update={"success": False})
    context = build_evidence_context(
        state_id=1,
        problem=river_pollution_problem(five_objective_variant=False),
        solver_results=[failed, _result(STOM)],
        reference_point=ASPIRATIONS,
        current_objectives=BASE,
    )

    assert _fact(context, "state-1-pareto-property").value["holds"] is False


# --- Type E: limits and targets ----------------------------------------------------------------------


def test_type_e_objective_on_its_limit() -> None:
    """RFish is at 4.04 because that is the limit the DM set, a hard bound in NIMBUS."""
    outcome = _ask("Why is RFish at 4.04?")

    assert outcome.status == "verified"
    assert "RFish is at 4.04 in solution 1, right on the limit you set (not past 4.04)" in outcome.answer.answer
    assert outcome.cited_evidence_ids == ["state-1-solution-0-bound-f_3"]


def test_type_e_target_not_reached_lists_the_limits_that_are_met() -> None:
    """WQCity stopped short of 6.28; the answer names the limit that is met, without calling it the cause."""
    outcome = _ask("Why didn't WQCity reach my aspiration?")

    text = outcome.answer.answer
    assert "WQCity reached 6.25 in solution 1, short of the 6.28 you asked for" in text
    assert "a target, not a guarantee" in text
    assert "these limits are reached: RFish (not past 4.04)" in text
    assert "because" not in text


def test_type_e_for_stom_falls_back_to_the_subproblem_reason() -> None:
    """STOM has no classification limits, so the reason is the subproblem."""
    text = _ask("Why is RFish at 3.44 in solution 2?", focus=1).answer.answer

    assert "STOM" in text and "does not enforce" in text


# --- Type D: Pareto property and local rate ----------------------------------------------------------


def _benchmark_context():
    """The v4 benchmark context (real solver multipliers, so it has trade-offs) plus Phase 3 facts."""
    path = Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v4.json"
    context = BenchmarkFile.model_validate_json(path.read_text(encoding="utf-8")).context
    reasons = [fact for fact in context.facts if fact.kind in {"classification", "preference_attribution"}]
    successes = {
        fact.source["solution_index"]: fact.value["success"] for fact in context.facts if fact.kind == "solver_status"
    }
    context.facts.extend(
        build_bound_facts(
            state_id=1,
            problem=river_pollution_problem(five_objective_variant=False),
            reason_facts=reasons,
            successes=successes,
        )
    )
    return context


def test_type_d_cannot_improve_without_another_getting_worse() -> None:
    """Pareto property and the observed changes; no trade-off rate until its convention is validated."""
    context = _benchmark_context()
    outcome = _ask("Why can't WQCity improve without RFish getting worse?", context=context)

    text = outcome.answer.answer
    assert outcome.status == "verified"
    assert "Pareto optimal, at least locally, provided each subproblem was solved to optimality" in text
    assert "WQCity can only get better if at least one other objective gets worse" in text
    assert "compared with the solution you classified, WQCity improved and RFish got worse" in text
    assert "units" not in text
    assert "state-1-pareto-property" in outcome.cited_evidence_ids
    assert not [evidence_id for evidence_id in outcome.cited_evidence_ids if "tradeoff" in evidence_id]
    assert verify_grounded_answer(outcome.answer, context, intent="attribution", mode="prose").accepted


# --- Type C: changes between iterations --------------------------------------------------------------

ASPIRATIONS_2 = {"f_1": 6.2, "f_2": NIMBUS["f_2"], "f_3": 4.5, "f_4": NIMBUS["f_4"]}
LATER = {"f_1": 6.21, "f_2": 3.2394, "f_3": 4.4, "f_4": -3.2959}
ASPIRATIONS_3 = {"f_1": 6.3, "f_2": STOM["f_2"], "f_3": 3.0, "f_4": STOM["f_4"]}
LATEST = {"f_1": 6.29, "f_2": 3.273, "f_3": 3.2, "f_4": -3.8947}


def _snapshot(state_id: int, sequence: int, results: list, aspirations=None, base=None) -> ExperimentStateSnapshot:
    return ExperimentStateSnapshot(
        state_id=state_id,
        parent_state_id=state_id - 1 if state_id else None,
        kind="xnimbus.solve_candidates" if aspirations else "xnimbus.initialize",
        sequence=sequence,
        on_selected_lineage=True,
        preference={"aspiration_levels": aspirations} if aspirations else None,
        current_objectives=base,
        solver_results=[_result(values) for values in results],
    )


def _history_context(*, selected: int):
    problem = river_pollution_problem(five_objective_variant=False)
    snapshots = [
        _snapshot(0, 1, [BASE]),
        _snapshot(1, 2, [NIMBUS, STOM], ASPIRATIONS, BASE),
        _snapshot(2, 3, [LATER], ASPIRATIONS_2, NIMBUS),
        # The DM went back and classified STOM's solution from step 2, not the step-3 result.
        _snapshot(3, 4, [LATEST], ASPIRATIONS_3, STOM),
    ][: selected + 1]
    state = snapshots[-1]
    context = build_evidence_context(
        state_id=state.state_id,
        problem=problem,
        solver_results=state.solver_results,
        reference_point=state.preference["aspiration_levels"],
        current_objectives=state.current_objectives,
    )
    context.facts.extend(
        build_experiment_facts(
            problem=problem,
            session_id=1,
            problem_id=1,
            selected_state_id=state.state_id,
            selected_solution_index=0,
            snapshots=snapshots,
        )
    )
    return context


def test_preference_change_records_class_and_base_point_changes() -> None:
    """Step 3 classified NIMBUS's step-2 solution; WQCity and RFish swapped improve and impair."""
    change = _fact(_history_context(selected=2), "experiment-state-2-preference-change").value

    assert change["base_point_from"] == {"state_id": 1, "sequence": 2, "solution_index": 0}
    assert {symbol: (c["from"]["class"], c["to"]["class"]) for symbol, c in change["class_changes"].items()} == {
        "f_1": ("improve_until", "impair_until"),
        "f_3": ("impair_until", "improve_until"),
    }
    assert change["base_point_changed"] is True


def _ask_history(context, message: str):
    return GroundedChatService(client=None).respond(message, context=context, profile=None, focus_solution_index=0)


def test_type_c_solution_classified_from_the_previous_iteration() -> None:
    """The previous iteration's solution is the one the DM classified, so type A reasons apply."""
    context = _history_context(selected=1)
    outcome = _ask_history(context, "Why is this solution different from the one in the previous iteration?")

    text = outcome.answer.answer
    assert outcome.status == "verified"
    assert text.startswith("The solution you classified in this iteration is solution 1 from step 1")
    assert "RFish got worse, from 5.04 to 4.04, because you allowed it to get worse" in text
    assert "Compared with solution 1 from step 1, the selected solution is better on" in text
    assert verify_grounded_answer(outcome.answer, context, intent="attribution").accepted


def test_type_c_classification_change_between_iterations() -> None:
    """When the classified solution is not from the previous iteration, the input change is described."""
    context = _history_context(selected=3)
    outcome = _ask_history(context, "Why is this solution different from the previous iteration?")

    text = outcome.answer.answer
    assert outcome.status == "verified"
    assert "Between step 3 and step 4, your classification changed:" in text
    assert "You also classified a different solution in step 4 than in step 3." in text
    assert "experiment-state-3-preference-change" in outcome.cited_evidence_ids
    assert verify_grounded_answer(outcome.answer, context, intent="attribution").accepted


def test_type_c_without_an_earlier_classification_is_still_refused() -> None:
    """The v4 fixture has no history facts, so cross-iteration why-questions stay refused."""
    outcome = _ask("Why is this solution different from the one in the previous iteration?")

    assert (outcome.status, outcome.reason) == ("abstained", "cross_iteration_attribution_unavailable")


def test_all_phase_3_reasons_pass_the_attribution_verifier() -> None:
    """Server-written reasons satisfy the same checks as model-written ones."""
    context = _context()
    for message, focus in [
        ("Why is RFish at 4.04?", 0),
        ("Why didn't WQCity reach my aspiration?", 0),
        ("Why can't WQCity improve without RFish getting worse?", 0),
    ]:
        outcome = _ask(message, focus=focus, context=context)
        assert verify_grounded_answer(outcome.answer, context, intent="attribution", mode="prose").accepted, message
