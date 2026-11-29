"""Phase 3 reasons: which classification limits a NIMBUS solution sits on, and the Pareto property.

The NIMBUS subproblem (``add_nimbus_sf_diff``) has hard constraints ``f_i(x) <= f_i(x_c)`` for objectives
classified improve, improve until or keep, and ``f_i(x) <= eps_i`` for impair until. The aspiration of an
improve-until objective is only a target in the min-max term. So, for the NIMBUS solution only, the server
can say which of these limits the solution sits on (``binding_bound``) and whether an improve-until target
was reached. Binding is decided from the objective values (slack), not from the Lagrange multipliers, whose
sign and scaling conventions are not yet validated for explanations (see
``docs/research/why-questions-explanations.md``, section 5).

``pareto_property`` records whether every pair of compared points (the classified solution and this
iteration's solutions) shows the Pareto pattern: one objective better and another worse. It is the basis for
"WQCity cannot improve without another objective getting worse", stated with its assumptions.
"""

from itertools import combinations
from typing import TYPE_CHECKING

from desdeo.api.attribution import fmt_pair
from desdeo.problem import Problem

if TYPE_CHECKING:
    from desdeo.api.evidence import EvidenceFact

BOUND_REL_TOL = 1e-4
"""A slack smaller than this share of the objective's ideal-nadir range counts as sitting on the limit."""
PARETO_ASSUMPTION = "pareto_optimal_if_subproblem_solved_to_optimality"
BASE_POINT = "classified"
"""Label of the solution the decision maker classified, in ``pareto_property`` pairs."""

_ON_CURRENT_VALUE = {"improve", "improve_until", "keep"}


def build_bound_facts(
    *,
    state_id: int,
    problem: Problem,
    reason_facts: list["EvidenceFact"],
    successes: dict[int, bool],
) -> list["EvidenceFact"]:
    """``binding_bound`` facts for the NIMBUS solution and one ``pareto_property`` fact for the state.

    ``reason_facts`` are the facts from ``build_attribution_facts``; nothing is returned without them.
    """
    from desdeo.api.evidence import EvidenceFact  # noqa: PLC0415 - evidence.py imports this module

    classification = next((fact for fact in reason_facts if fact.kind == "classification"), None)
    if classification is None:
        return []
    objectives = {objective.symbol: objective for objective in problem.objectives}
    scale = {
        symbol: (BOUND_REL_TOL * abs(float(o.ideal) - float(o.nadir)), 1.0 if o.maximize else -1.0)
        for symbol, o in objectives.items()
    }

    solutions: dict[int, dict[str, float]] = {}
    scalarizations: dict[int, str] = {}
    facts: list[EvidenceFact] = []
    for fact in reason_facts:
        if fact.kind != "preference_attribution":
            continue
        index, v = fact.source["solution_index"], fact.value
        solutions.setdefault(index, {})[v["symbol"]] = v["solution_value"]
        scalarizations[index] = v["scalarization"]
        if v["scalarization"] != "NIMBUS" or v["classification"] == "free":
            continue
        facts.append(_binding_fact(EvidenceFact, state_id, index, v, scale[v["symbol"]]))

    base = {symbol: entry["base_value"] for symbol, entry in classification.value["objectives"].items()}
    all_successful = bool(solutions) and all(successes.get(index, False) for index in solutions)
    facts.append(
        _pareto_fact(
            EvidenceFact,
            state_id,
            points={BASE_POINT: base} | {f"solution-{i}": values for i, values in sorted(solutions.items())},
            scalarizations=scalarizations,
            all_successful=all_successful,
            scale=scale,
        )
    )
    return facts


def _binding_fact(fact_cls, state_id: int, index: int, v: dict, scale: tuple[float, float]) -> "EvidenceFact":
    tolerance, sign = scale
    cls, value, level = v["classification"], v["solution_value"], v["level"]
    bound_kind = "base_value" if cls in _ON_CURRENT_VALUE else "reservation"
    bound = v["base_value"] if bound_kind == "base_value" else level
    slack = sign * (value - bound)  # positive: inside the limit
    record = {
        "symbol": v["symbol"],
        "name": v["name"],
        "classification": cls,
        "bound_kind": bound_kind,
        "bound": bound,
        "solution_value": value,
        "slack": slack,
        "binding": abs(slack) <= tolerance,
        "violated": slack < -tolerance,
        "tolerance": tolerance,
        "method": "slack_from_objective_values",
    }
    if cls == "improve_until" and level is not None:
        record["aspiration"] = level
        record["aspiration_reached"] = sign * (value - level) >= -tolerance
    return fact_cls(
        evidence_id=f"state-{state_id}-solution-{index}-bound-{v['symbol']}",
        kind="binding_bound",
        value=record,
        source={"state_id": state_id, "solution_index": index, "field": "derived.nimbus_bounds"},
    )


def _pareto_fact(  # noqa: PLR0913
    fact_cls,
    state_id: int,
    *,
    points: dict[str, dict[str, float]],
    scalarizations: dict[int, str],
    all_successful: bool,
    scale: dict[str, tuple[float, float]],
) -> "EvidenceFact":
    mixed, equal, dominated = 0, 0, []
    for (first, a), (second, b) in combinations(points.items(), 2):
        gains = {s: scale[s][1] * (b[s] - a[s]) for s in a if s in b}
        better = any(gain > scale[s][0] for s, gain in gains.items())
        worse = any(gain < -scale[s][0] for s, gain in gains.items())
        if better and worse:
            mixed += 1
        elif not better and not worse:
            equal += 1
        else:
            dominated.append([first, second])
    return fact_cls(
        evidence_id=f"state-{state_id}-pareto-property",
        kind="pareto_property",
        value={
            "points": list(points),
            "scalarizations": {f"solution-{index}": name for index, name in sorted(scalarizations.items())},
            "all_successful": all_successful,
            "pairs_total": len(points) * (len(points) - 1) // 2,
            "pairs_with_mixed_change": mixed,
            "pairs_equal": equal,
            "dominated_pairs": dominated,
            "holds": all_successful and not dominated,
            "assumption": PARETO_ASSUMPTION,
            "qualifier": "at least locally",
        },
        source={"state_id": state_id, "field": "derived.pareto_check"},
    )


# --- Rendering (server-written reasons) --------------------------------------------------------------


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def render_bound_reason(fact: "EvidenceFact", binding_others: list["EvidenceFact"]) -> str:
    """Type E: why an objective has this value in the NIMBUS solution (which limit it sits on, if any)."""
    v = fact.value
    name, cls, value = v["name"], v["classification"], _fmt(v["solution_value"])
    solution = f"solution {fact.source['solution_index'] + 1}"
    if cls == "improve_until" and v.get("aspiration_reached") is False:
        text = (
            f"{name} reached {value} in {solution}, short of the {_fmt(v['aspiration'])} you asked for. In the "
            "NIMBUS subproblem the level you ask for is a target, not a guarantee: the solution gets as close to "
            "your targets as the limits you set for the other objectives allow, if the subproblem was solved to "
            "optimality."
        )
        if binding_others:
            limits = ", ".join(f"{o.value['name']} ({_limit_phrase(o)})" for o in binding_others)
            text += f" In {solution}, these limits are reached: {limits}."
        return text
    if cls == "improve_until":
        return f"{name} reached {value} in {solution}, which meets the {_fmt(v['aspiration'])} you asked for."
    value, bound = fmt_pair(v["solution_value"], v["bound"])
    at, limit = f"{name} is at {value} in {solution}", _limit_phrase(fact, bound)
    if v["binding"]:
        return (
            f"{at}, right on the limit you set ({limit}). The NIMBUS subproblem, which produced this solution, "
            "treats that limit as a hard bound."
        )
    if v["violated"]:
        return (
            f"{at}, outside the limit you set ({limit}). The NIMBUS subproblem should not allow this, so check "
            "whether the solver reported success."
        )
    return f"{at}, inside the limit you set ({limit}), so that limit is not active in this solution."


def _limit_phrase(fact: "EvidenceFact", bound: str | None = None) -> str:
    v = fact.value
    shown = bound or _fmt(v["bound"])
    if v["bound_kind"] == "reservation":
        return f"not past {shown}"
    return f"no worse than {shown}, its value in the solution you classified"


def render_pareto_reason(pareto: "EvidenceFact", improved: str, solution_index: int | None) -> str:
    """Type D: why one objective cannot improve without another getting worse."""
    where = f"Solution {solution_index + 1}" if solution_index is not None else "Each solution in this iteration"
    return (
        f"{where} and the solution you classified are Pareto optimal, {pareto.value['qualifier']}, provided "
        "each subproblem was solved to optimality; the solver reported success for every solution here. On the "
        f"Pareto front, {improved} can only get better if at least one other objective gets worse."
    )
