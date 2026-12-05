"""Tests for full experiment evidence awareness (Pillar 1): inputs, constraints, all iterations."""

from desdeo.api.evidence import build_evidence_context
from desdeo.api.experiment_context import ExperimentStateSnapshot, build_experiment_facts
from desdeo.api.grounded_chat import GroundedChatService
from desdeo.problem import Constraint, ConstraintTypeEnum, Objective, Problem, Variable, VariableTypeEnum
from desdeo.tools import SolverResults


def _sample_problem() -> Problem:
    return Problem(
        name="River test",
        description="Test problem",
        variables=[
            Variable(
                name="Mill treatment",
                symbol="x_1",
                variable_type=VariableTypeEnum.real,
                lowerbound=0.3,
                upperbound=1.0,
            ),
            Variable(
                name="City treatment",
                symbol="x_2",
                variable_type=VariableTypeEnum.real,
                lowerbound=0.3,
                upperbound=1.0,
            ),
        ],
        objectives=[
            Objective(name="WQCity", symbol="f_1", func="x_1 + x_2", maximize=True, ideal=6.34, nadir=4.75),
            Objective(name="RFish", symbol="f_2", func="2*x_1 - x_2", maximize=True, ideal=7.50, nadir=0.32),
        ],
        constraints=[
            Constraint(
                name="Min treatment sum",
                symbol="g_1",
                cons_type=ConstraintTypeEnum.LTE,
                func="0.6 - x_1 - x_2",
            )
        ],
    )


def test_evidence_context_exposes_variables_bounds_and_constraints() -> None:
    """Problem context and variable facts include names, bounds, bound-hit flags, and constraints."""
    problem = _sample_problem()
    result = SolverResults(
        optimal_objectives={"f_1": 5.8, "f_2": 4.2},
        optimal_variables={"x_1": 0.65, "x_2": 1.0},
        success=True,
        message="Optimal",
    )
    context = build_evidence_context(state_id=10, problem=problem, solver_results=[result])

    problem_fact = next(f for f in context.facts if f.kind == "problem_context")
    assert len(problem_fact.value["variables"]) == 2
    assert problem_fact.value["variables"][0]["name"] == "Mill treatment"
    assert len(problem_fact.value["constraints"]) == 1
    assert problem_fact.value["constraints"][0]["symbol"] == "g_1"

    x2_fact = next(f for f in context.facts if f.kind == "variable_value" and f.value["symbol"] == "x_2")
    assert x2_fact.value["name"] == "City treatment"
    assert x2_fact.value["lowerbound"] == 0.3
    assert x2_fact.value["upperbound"] == 1.0
    assert x2_fact.value["at_bound"] == "upper"


def test_chat_answers_input_variable_question_with_bounds() -> None:
    """Asking for decision inputs returns variable names, values, ranges, and bound status."""
    problem = _sample_problem()
    result = SolverResults(
        optimal_objectives={"f_1": 5.8, "f_2": 4.2},
        optimal_variables={"x_1": 0.65, "x_2": 1.0},
        success=True,
        message="Optimal",
    )
    context = build_evidence_context(state_id=10, problem=problem, solver_results=[result])
    outcome = GroundedChatService(client=None, mode="template").respond(
        "What input values produced solution 1?", context=context, profile=None, focus_solution_index=0
    )
    assert outcome.status in {"verified", "fallback"}
    assert any("variable-x_1" in eid for eid in outcome.cited_evidence_ids)
    assert any("variable-x_2" in eid for eid in outcome.cited_evidence_ids)
    assert "City treatment" in outcome.answer.answer
    assert "upper bound" in outcome.answer.answer


def test_experiment_facts_capture_inferred_classifications_and_variable_deltas() -> None:
    """Full experiment facts record per-step classifications, scalarizations, and input deltas."""
    problem = _sample_problem()
    r1 = SolverResults(
        optimal_objectives={"f_1": 5.4, "f_2": 4.8},
        optimal_variables={"x_1": 0.55, "x_2": 0.80},
        success=True,
        message="Init",
    )
    r2 = SolverResults(
        optimal_objectives={"f_1": 5.8, "f_2": 4.2},
        optimal_variables={"x_1": 0.65, "x_2": 1.0},
        lagrange_multipliers={"mu_f_1": 0.5, "mu_f_2": 0.25},
        success=True,
        message="Solved",
    )
    snapshots = [
        ExperimentStateSnapshot(
            state_id=1,
            parent_state_id=None,
            kind="xnimbus.initialize",
            sequence=1,
            on_selected_lineage=True,
            solver_results=[r1],
        ),
        ExperimentStateSnapshot(
            state_id=2,
            parent_state_id=1,
            kind="xnimbus.solve_candidates",
            sequence=2,
            on_selected_lineage=True,
            preference={"aspiration_levels": {"f_1": 6.0, "f_2": 4.0}},
            current_objectives={"f_1": 5.4, "f_2": 4.8},
            solver_results=[r2],
        ),
    ]
    facts = build_experiment_facts(
        problem=problem,
        session_id=1,
        problem_id=1,
        selected_state_id=2,
        selected_solution_index=0,
        snapshots=snapshots,
    )

    pref_fact = next(f for f in facts if f.kind == "preference_history")
    assert "inferred_classification" in pref_fact.value
    assert pref_fact.value["inferred_classification"]["f_1"]["class"] in {"<", "<="}
    assert pref_fact.value["inferred_classification"]["f_1"]["level"] == 6.0

    sol_fact = next(f for f in facts if f.kind == "experiment_solution" and f.value["state_id"] == 2)
    assert sol_fact.value["scalarization"] == "NIMBUS"
    assert sol_fact.value["has_active_multipliers"] is True
    assert sol_fact.value["variable_names"]["x_1"] == "Mill treatment"

    cmp_fact = next(f for f in facts if f.kind == "history_comparison")
    assert cmp_fact.value["variable_deltas_selected_minus_other"]["x_1"] == 0.1
    assert cmp_fact.value["variable_deltas_selected_minus_other"]["x_2"] == 0.2


def test_comparison_table_never_mixes_multiple_solution_pairs() -> None:
    """With 3 solutions, build_presentation must not mix Sol 3 rows into a 'Sol 1 vs Sol 2' table."""
    from desdeo.api.evidence import EvidenceContext, EvidenceFact  # noqa: PLC0415
    from desdeo.api.presentation import build_presentation  # noqa: PLC0415

    facts = [
        EvidenceFact(
            evidence_id="s-0-f1",
            kind="objective_value",
            value={"symbol": "f_1", "name": "WQCity", "value": 6.2},
            source={"state_id": 1, "solution_index": 0},
        ),
        EvidenceFact(
            evidence_id="s-1-f1",
            kind="objective_value",
            value={"symbol": "f_1", "name": "WQCity", "value": 6.0},
            source={"state_id": 1, "solution_index": 1},
        ),
        EvidenceFact(
            evidence_id="s-2-f1",
            kind="objective_value",
            value={"symbol": "f_1", "name": "WQCity", "value": 5.5},
            source={"state_id": 1, "solution_index": 2},
        ),
        EvidenceFact(
            evidence_id="cmp-0-1-f1",
            kind="solution_comparison",
            value={"symbol": "f_1", "name": "WQCity", "solution_a": 0, "solution_b": 1, "difference": 0.2},
            source={"state_id": 1},
        ),
        EvidenceFact(
            evidence_id="cmp-0-2-f1",
            kind="solution_comparison",
            value={"symbol": "f_1", "name": "WQCity", "solution_a": 0, "solution_b": 2, "difference": 0.7},
            source={"state_id": 1},
        ),
    ]
    ctx = EvidenceContext(state_id=1, facts=facts)
    pres = build_presentation(
        cited_evidence_ids=["cmp-0-1-f1", "cmp-0-2-f1"],
        context=ctx,
        focus_solution_index=0,
    )
    # Two distinct solution pairs cited -> must omit the table rather than mislabel Sol 3 under Sol 2.
    assert pres is None or pres.data_table is None
