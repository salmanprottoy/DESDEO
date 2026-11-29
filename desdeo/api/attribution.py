"""Method-level reasons for why-questions about XNIMBUS solutions (Phase 1).

A why-answer is grounded in two server-computed facts: how the decision maker classified each objective
(reconstructed with ``infer_classifications`` from the aspiration levels and the solution they classified)
and which subproblem produced a solution. Only the NIMBUS subproblem enforces the classification as
limits; STOM, ASF and GUESS use the same values as a target. So "X got worse because you allowed it to"
is stated only for the NIMBUS solution, and for the others the reason given is the subproblem.
Every sentence here is written by the server from these facts; no model text is involved.
"""

from typing import TYPE_CHECKING, Literal

from desdeo.api.routers.xnimbus import SCALARIZATION_ORDER
from desdeo.mcdm.nimbus import NimbusError, infer_classifications
from desdeo.problem import Problem

if TYPE_CHECKING:
    from desdeo.api.evidence import EvidenceContext, EvidenceFact

ATTRIBUTION_REL_TOL = 1e-4
"""Changes smaller than this share of an objective's ideal-nadir range count as "equal"."""

_CLASS_LABELS = {"<": "improve", "<=": "improve_until", "=": "keep", ">=": "impair_until", "0": "free"}
_IMPROVE = {"improve", "improve_until"}
_IMPAIR = {"impair_until", "free"}
_SUBPROBLEM_NAMES = {
    "NIMBUS": "the NIMBUS subproblem",
    "STOM": "the satisficing trade-off method (STOM)",
    "ASF": "an achievement scalarizing function (ASF)",
    "GUESS": "the GUESS method",
}
REASON_KINDS = frozenset(
    {
        "classification",
        "scalarization_identity",
        "preference_attribution",
        "binding_bound",
        "pareto_property",
        "preference_change",
    }
)

Change = Literal["better", "worse", "equal"]


def build_attribution_facts(
    *,
    state_id: int,
    problem: Problem,
    current_objectives: dict[str, float] | None,
    reference_point: dict[str, float] | None,
    solutions: list[tuple[int, dict[str, float]]],
) -> list["EvidenceFact"]:
    """Classification, per-solution subproblem identity and per-objective attribution facts.

    Returns no facts when the classified solution (``current_objectives``) or the aspiration levels are
    missing, or the classification cannot be reconstructed; why-questions are then refused.
    """
    from desdeo.api.evidence import EvidenceFact  # noqa: PLC0415 - evidence.py imports this module

    if not current_objectives or not reference_point:
        return []
    try:
        inferred = infer_classifications(problem, current_objectives, reference_point)
    except (NimbusError, KeyError, TypeError):
        return []
    objectives = {objective.symbol: objective for objective in problem.objectives}
    if set(inferred) != set(objectives):
        return []

    classes = {symbol: _CLASS_LABELS[inferred[symbol][0]] for symbol in objectives}
    levels = {symbol: inferred[symbol][1] for symbol in objectives}
    improve_set = [symbol for symbol in objectives if classes[symbol] in _IMPROVE]
    impair_set = [symbol for symbol in objectives if classes[symbol] in _IMPAIR]
    facts = [
        EvidenceFact(
            evidence_id=f"state-{state_id}-classification",
            kind="classification",
            value={
                "objectives": {
                    symbol: {
                        "name": objective.name,
                        "class": classes[symbol],
                        "level": levels[symbol],
                        "base_value": current_objectives[symbol],
                        "aspiration": reference_point[symbol],
                    }
                    for symbol, objective in objectives.items()
                },
                "method": "infer_classifications",
            },
            source={"state_id": state_id, "field": "state.preferences+state.current_objectives"},
        )
    ]

    for index, values in solutions:
        if index >= len(SCALARIZATION_ORDER) or set(values) != set(objectives):
            continue
        scalarization = SCALARIZATION_ORDER[index]
        enforced = scalarization == "NIMBUS"
        source = {"state_id": state_id, "solution_index": index}
        attributions = []
        for symbol, objective in objectives.items():
            tolerance = ATTRIBUTION_REL_TOL * abs(float(objective.ideal) - float(objective.nadir))
            sign = 1.0 if objective.maximize else -1.0
            base, value = current_objectives[symbol], values[symbol]
            gain = (value - base) * sign
            change: Change = "better" if gain > tolerance else "worse" if gain < -tolerance else "equal"
            level = levels[symbol]
            if classes[symbol] in {"improve", "improve_until", "keep"}:
                violated = change == "worse"
            elif classes[symbol] == "impair_until" and level is not None:
                violated = (value - level) * sign < -tolerance
            else:
                violated = False
            attributions.append(
                EvidenceFact(
                    evidence_id=f"state-{state_id}-solution-{index}-attribution-{symbol}",
                    kind="preference_attribution",
                    value={
                        "symbol": symbol,
                        "name": objective.name,
                        "classification": classes[symbol],
                        "level": level,
                        "base_value": base,
                        "solution_value": value,
                        "observed_change": change,
                        "delta": value - base,
                        "scalarization": scalarization,
                        "guarantee": "hard_bound" if enforced else "reference_point_only",
                        "consistent_with_classification": not violated,
                        "improve_set": improve_set,
                        "impair_set": impair_set,
                    },
                    source={**source, "field": "derived.classification_vs_solution"},
                )
            )
        facts.append(
            EvidenceFact(
                evidence_id=f"state-{state_id}-solution-{index}-scalarization",
                kind="scalarization_identity",
                value={
                    "scalarization": scalarization,
                    "uses_classification_constraints": enforced,
                    "bound_violations": [
                        fact.value["symbol"]
                        for fact in attributions
                        if not fact.value["consistent_with_classification"]
                    ],
                },
                source={**source, "field": "derived.scalarization_order"},
            )
        )
        facts.extend(attributions)
    return facts


# --- Rendering (server-written reasons) --------------------------------------------------------------


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def fmt_pair(first: float, second: float) -> tuple[str, str]:
    """Two values with enough decimals (2 to 6) that a real difference stays visible."""
    for digits in range(2, 7):
        a, b = f"{first:.{digits}f}", f"{second:.{digits}f}"
        if a != b:
            return a, b
    return f"{first:.2f}", f"{second:.2f}"


def _class_phrase(classification: str, level: float | None) -> str:
    return {
        "improve": "to improve",
        "improve_until": f"to improve until {_fmt(level)}" if level is not None else "to improve",
        "keep": "to stay as it is",
        "impair_until": f"to get worse, but not past {_fmt(level)}" if level is not None else "to get worse",
        "free": "to change freely",
    }[classification]


def _names(symbols: list[str], names: dict[str, str]) -> str:
    labels = [names.get(symbol, symbol) for symbol in symbols]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def render_objective_reason(fact: "EvidenceFact", *, explain_subproblem: bool = True) -> str:
    """Why one objective changed as it did in one solution.

    ``explain_subproblem=False`` leaves out the sentence on what a non-NIMBUS subproblem does, for answers
    that already state it once.
    """
    v = fact.value
    name, cls, observed = v["name"], v["classification"], v["observed_change"]
    phrase = _class_phrase(cls, v["level"])
    base, value = fmt_pair(v["base_value"], v["solution_value"])
    change = {
        "better": f"{name} improved from {base} to {value}",
        "worse": f"{name} got worse, from {base} to {value},",
        "equal": f"{name} stayed at {base},",
    }[observed]
    if v["guarantee"] == "hard_bound":
        if observed == "worse" and cls in _IMPAIR:
            return (
                f"{change} because you allowed it {phrase}. In the NIMBUS subproblem, which produced this "
                "solution, only objectives you allowed to get worse can get worse."
            )
        if observed == "better" and cls in _IMPROVE:
            return (
                f"{change} because you asked it {phrase}; the NIMBUS subproblem, which produced this solution, "
                "optimizes the objectives you asked to improve."
            )
        if observed == "better" and cls == "keep":
            return (
                f"{change}. You asked it {phrase}; the NIMBUS subproblem only prevents it from getting worse, "
                "so it may still improve."
            )
        if observed == "better":
            return (
                f"{change} although you allowed it to get worse: your classification set a limit, not a target, "
                "so the NIMBUS subproblem did not have to make it worse."
            )
        if observed == "equal":
            return f"{change} and you asked it {phrase}."
        return (
            f"{change} although you asked it {phrase}. The NIMBUS subproblem should not allow this, so check "
            "whether the solver reported success."
        )
    subproblem = _SUBPROBLEM_NAMES.get(v["scalarization"], v["scalarization"])
    target = (
        f"This solution comes from {subproblem}, which uses your classification values as a target but "
        "does not enforce them as limits."
        if explain_subproblem
        else ""
    )
    if not v["consistent_with_classification"]:
        if cls == "impair_until":
            return f"{change} past the limit you set, although you allowed it {phrase}. {target}".strip()
        return f"{change} although you asked it {phrase}. {target}".strip()
    return f"{change}{',' if observed == 'better' else ''} and you asked it {phrase}. {target}".strip()


def render_contrast(fact: "EvidenceFact", names: dict[str, str]) -> str | None:
    """Which objectives the DM asked to improve and which they allowed to get worse."""
    improve, impair = fact.value["improve_set"], fact.value["impair_set"]
    if not improve or not impair:
        return None
    return (
        f"In this classification you asked {_names(improve, names)} to improve and allowed "
        f"{_names(impair, names)} to get worse."
    )


def render_solution_difference(identities: list["EvidenceFact"], names: dict[str, str]) -> str:
    """Why solutions from the same classification differ: they come from different subproblems."""
    ordered = sorted(identities, key=lambda fact: fact.source["solution_index"])
    labels = [str(fact.source["solution_index"] + 1) for fact in ordered]
    which = ", ".join(
        f"solution {label} from {fact.value['scalarization']}" for label, fact in zip(labels, ordered, strict=True)
    )
    parts = [
        f"Solutions {_names(labels, {})} come from the same classification but from different subproblems: {which}."
    ]
    if any(fact.value["uses_classification_constraints"] for fact in ordered):
        parts.append(
            "The NIMBUS subproblem enforces your classification as limits: objectives you asked to improve or keep "
            "cannot get worse, and objectives you allowed to get worse stay within your limits."
        )
    others = [fact for fact in ordered if not fact.value["uses_classification_constraints"]]
    if others:
        listed = _names([_SUBPROBLEM_NAMES.get(f.value["scalarization"], f.value["scalarization"]) for f in others], {})
        parts.append(
            f"{listed[0].upper() + listed[1:]} {'uses' if len(others) == 1 else 'use'} your classification values "
            "as a target without enforcing them as limits."
        )
    for fact in ordered:
        if fact.value["bound_violations"]:
            parts.append(
                f"In solution {fact.source['solution_index'] + 1}, {_names(fact.value['bound_violations'], names)} "
                f"ended up outside your classification, which {fact.value['scalarization']} allows."
            )
    return " ".join(parts)


def objective_names(context: "EvidenceContext") -> dict[str, str]:
    """Objective symbol to problem name, from the problem context fact."""
    for fact in context.facts:
        if fact.kind == "problem_context":
            return {
                str(o.get("symbol")): str(o.get("name") or o.get("symbol"))
                for o in fact.value.get("objectives", [])
                if isinstance(o, dict)
            }
    return {}


def attribution_facts(context: "EvidenceContext", kind: str, solution_index: int | None = None) -> list["EvidenceFact"]:
    """Reason facts of one kind, optionally for one solution."""
    return [
        fact
        for fact in context.facts
        if fact.kind == kind and (solution_index is None or fact.source.get("solution_index") == solution_index)
    ]
