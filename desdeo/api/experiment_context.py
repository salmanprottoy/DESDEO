"""Read-only evidence models for one XNIMBUS decision experiment."""

from typing import Any

from pydantic import BaseModel, Field

from desdeo.api.attribution import SCALARIZATION_ORDER, infer_classifications
from desdeo.api.attribution_history import build_preference_change_facts
from desdeo.api.evidence import MULTIPLIER_TOL, EvidenceFact
from desdeo.problem import Problem
from desdeo.tools import SolverResults


class ExperimentStateSnapshot(BaseModel):
    """Authorized, immutable inputs extracted from one stored XNIMBUS state."""

    state_id: int
    parent_state_id: int | None
    kind: str
    sequence: int
    on_selected_lineage: bool
    preference: dict[str, Any] | None = None
    current_objectives: dict[str, float] | None = None
    """The solution the decision maker classified in this state, when the state records it."""
    solver_results: list[SolverResults] = Field(default_factory=list)


def build_experiment_facts(  # noqa: PLR0913 - public keyword-only experiment builder
    *,
    problem: Problem,
    session_id: int | None,
    problem_id: int,
    selected_state_id: int,
    selected_solution_index: int,
    snapshots: list[ExperimentStateSnapshot],
) -> list[EvidenceFact]:
    """Build deterministic facts for a complete authorized decision experiment."""
    solution_count = sum(len(snapshot.solver_results) for snapshot in snapshots)
    objective_names = {objective.symbol: objective.name for objective in problem.objectives}
    variable_names = {
        variable.symbol: (getattr(variable, "name", None) or variable.symbol)
        for variable in (getattr(problem, "variables", None) or [])
        if isinstance(getattr(variable, "symbol", None), str)
    }
    session_key = str(session_id) if session_id is not None else "none"
    facts = [
        EvidenceFact(
            evidence_id=f"experiment-session-{session_key}-problem-{problem_id}-summary",
            kind="experiment_summary",
            value={
                "session_id": session_id,
                "problem_id": problem_id,
                "selected_state_id": selected_state_id,
                "selected_solution_index": selected_solution_index,
                "state_count": len(snapshots),
                "solution_count": solution_count,
                "read_only": True,
            },
            source={"field": "experiment.authorized_scope"},
        )
    ]

    for snapshot in snapshots:
        facts.append(
            EvidenceFact(
                evidence_id=f"experiment-state-{snapshot.state_id}",
                kind="iteration",
                value={
                    "state_id": snapshot.state_id,
                    "parent_state_id": snapshot.parent_state_id,
                    "kind": snapshot.kind,
                    "sequence": snapshot.sequence,
                    "on_selected_lineage": snapshot.on_selected_lineage,
                    "solution_count": len(snapshot.solver_results),
                },
                source={"state_id": snapshot.state_id, "field": "statedb"},
            )
        )
        if snapshot.preference is not None:
            pref_value: dict[str, Any] = {
                "state_id": snapshot.state_id,
                "sequence": snapshot.sequence,
                "preference": snapshot.preference,
            }
            aspirations = (
                snapshot.preference.get("aspiration_levels")
                if isinstance(snapshot.preference, dict)
                else None
            )
            if isinstance(aspirations, dict) and snapshot.current_objectives:
                numeric_asp = {
                    k: float(v)
                    for k, v in aspirations.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if numeric_asp:
                    inferred = infer_classifications(
                        problem=problem,
                        current_objectives=snapshot.current_objectives,
                        reference_point=numeric_asp,
                    )
                    pref_value["inferred_classification"] = {
                        sym: {"class": code, "level": level}
                        for sym, (code, level) in inferred.items()
                    }
            facts.append(
                EvidenceFact(
                    evidence_id=f"experiment-state-{snapshot.state_id}-preference",
                    kind="preference_history",
                    value=pref_value,
                    source={"state_id": snapshot.state_id, "field": "state.preferences"},
                )
            )
        for solution_index, result in enumerate(snapshot.solver_results):
            raw_mults = (
                {
                    k: float(v)
                    for k, v in result.lagrange_multipliers.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if isinstance(result.lagrange_multipliers, dict)
                else {}
            )
            sol_value: dict[str, Any] = {
                "state_id": snapshot.state_id,
                "sequence": snapshot.sequence,
                "solution_index": solution_index,
                "objective_values": result.optimal_objectives,
                "objective_names": objective_names,
                "variable_values": result.optimal_variables,
                "variable_names": variable_names,
                "success": result.success,
                "message": result.message,
            }
            if 0 <= solution_index < len(SCALARIZATION_ORDER) and snapshot.kind == "xnimbus.solve_candidates":
                sol_value["scalarization"] = SCALARIZATION_ORDER[solution_index]
            if raw_mults:
                sol_value["lagrange_multipliers"] = raw_mults
                sol_value["has_active_multipliers"] = any(abs(v) > MULTIPLIER_TOL for v in raw_mults.values())
            facts.append(
                EvidenceFact(
                    evidence_id=f"experiment-state-{snapshot.state_id}-solution-{solution_index}",
                    kind="experiment_solution",
                    value=sol_value,
                    source={
                        "state_id": snapshot.state_id,
                        "solution_index": solution_index,
                        "field": "state.solver_results",
                    },
                )
            )

    facts.extend(build_preference_change_facts(problem=problem, snapshots=snapshots))

    selected = _find_solution(snapshots, selected_state_id, selected_solution_index)
    if selected is None:
        return facts
    selected_snapshot, selected_result = selected
    directions = {objective.symbol: objective.maximize for objective in problem.objectives}
    for snapshot in snapshots:
        for solution_index, result in enumerate(snapshot.solver_results):
            if snapshot.state_id == selected_state_id and solution_index == selected_solution_index:
                continue
            facts.append(
                _comparison_fact(
                    selected=(selected_snapshot, selected_solution_index, selected_result),
                    other=(snapshot, solution_index, result),
                    directions=directions,
                    objective_names=objective_names,
                )
            )
    return facts


def _find_solution(
    snapshots: list[ExperimentStateSnapshot],
    state_id: int,
    solution_index: int,
) -> tuple[ExperimentStateSnapshot, SolverResults] | None:
    for snapshot in snapshots:
        if snapshot.state_id == state_id and 0 <= solution_index < len(snapshot.solver_results):
            return snapshot, snapshot.solver_results[solution_index]
    return None


def _comparison_fact(
    *,
    selected: tuple[ExperimentStateSnapshot, int, SolverResults],
    other: tuple[ExperimentStateSnapshot, int, SolverResults],
    directions: dict[str, bool],
    objective_names: dict[str, str],
) -> EvidenceFact:
    selected_snapshot, selected_solution_index, selected_result = selected
    other_snapshot, other_solution_index, other_result = other
    shared = sorted(set(selected_result.optimal_objectives) & set(other_result.optimal_objectives))
    deltas: dict[str, float] = {}
    better: list[str] = []
    worse: list[str] = []
    equal: list[str] = []
    for symbol in shared:
        selected_value = selected_result.optimal_objectives[symbol]
        other_value = other_result.optimal_objectives[symbol]
        if not isinstance(selected_value, int | float) or not isinstance(other_value, int | float):
            continue
        delta = round(float(selected_value) - float(other_value), 12)
        deltas[symbol] = delta
        if delta == 0:
            equal.append(symbol)
        elif (delta > 0) == directions.get(symbol, True):
            better.append(symbol)
        else:
            worse.append(symbol)
    shared_vars = sorted(set(selected_result.optimal_variables) & set(other_result.optimal_variables))
    var_deltas: dict[str, float] = {}
    for var_symbol in shared_vars:
        sel_var = selected_result.optimal_variables[var_symbol]
        oth_var = other_result.optimal_variables[var_symbol]
        if isinstance(sel_var, int | float) and isinstance(oth_var, int | float):
            var_deltas[var_symbol] = round(float(sel_var) - float(oth_var), 12)
    return EvidenceFact(
        evidence_id=(
            f"experiment-selected-{selected_snapshot.state_id}-{selected_solution_index}-"
            f"vs-{other_snapshot.state_id}-{other_solution_index}"
        ),
        kind="history_comparison",
        value={
            "selected_state_id": selected_snapshot.state_id,
            "selected_sequence": selected_snapshot.sequence,
            "selected_solution_index": selected_solution_index,
            "other_state_id": other_snapshot.state_id,
            "other_sequence": other_snapshot.sequence,
            "other_solution_index": other_solution_index,
            "objective_deltas_selected_minus_other": deltas,
            "variable_deltas_selected_minus_other": var_deltas,
            "selected_better_objectives": better,
            "selected_worse_objectives": worse,
            "equal_objectives": equal,
            "objective_names": {symbol: objective_names.get(symbol, symbol) for symbol in shared},
        },
        source={
            "state_id": selected_snapshot.state_id,
            "compared_state_id": other_snapshot.state_id,
            "field": "derived.experiment_comparison",
        },
    )
