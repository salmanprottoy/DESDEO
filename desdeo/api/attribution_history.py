"""Phase 3, type C: why this iteration's solution differs from an earlier one.

The server compares the inputs of two iterations: the classification (reconstructed per state with
``infer_classifications``) and the solution the decision maker classified. Outputs are already compared by
``history_comparison`` facts. Earlier trade-off rates are never used, because XNIMBUS treats them as valid
only near their own solution.
"""

from typing import TYPE_CHECKING, Any

from desdeo.mcdm.nimbus import NimbusError, infer_classifications
from desdeo.problem import Problem

if TYPE_CHECKING:
    from desdeo.api.evidence import EvidenceFact
    from desdeo.api.experiment_context import ExperimentStateSnapshot

_CLASS_LABELS = {"<": "improve", "<=": "improve_until", "=": "keep", ">=": "impair_until", "0": "free"}
_CLASS_PHRASES = {
    "improve": "improve",
    "improve_until": "improve until {level}",
    "keep": "keep",
    "impair_until": "impair until {level}",
    "free": "change freely",
}
SAME_POINT_TOL = 1e-9


def _numbers(mapping: object) -> dict[str, float] | None:
    if not isinstance(mapping, dict) or not mapping:
        return None
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in mapping.values()):
        return None
    return {str(key): float(value) for key, value in mapping.items()}


def snapshot_classification(
    problem: Problem, snapshot: "ExperimentStateSnapshot"
) -> tuple[dict[str, dict[str, Any]], dict[str, float]] | None:
    """The classification a state was solved with, and the solution it classified, if both are stored."""
    preference = snapshot.preference or {}
    base = _numbers(snapshot.current_objectives) or _numbers(preference.get("current_objectives"))
    aspirations = _numbers(preference.get("aspiration_levels"))
    if base is None or aspirations is None:
        return None
    try:
        inferred = infer_classifications(problem, base, aspirations)
    except (NimbusError, KeyError, TypeError):
        return None
    if set(inferred) != {objective.symbol for objective in problem.objectives}:
        return None
    classes = {symbol: {"class": _CLASS_LABELS[code], "level": level} for symbol, (code, level) in inferred.items()}
    return classes, base


def _same_point(first: dict[str, float], second: object) -> bool:
    other = _numbers(second)
    if other is None or set(other) != set(first):
        return False
    return all(abs(first[key] - other[key]) <= SAME_POINT_TOL * max(1.0, abs(first[key])) for key in first)


def build_preference_change_facts(
    *, problem: Problem, snapshots: list["ExperimentStateSnapshot"]
) -> list["EvidenceFact"]:
    """One ``preference_change`` fact per classified state on the selected lineage."""
    from desdeo.api.evidence import EvidenceFact  # noqa: PLC0415 - evidence.py is imported by the caller

    names = {objective.symbol: objective.name for objective in problem.objectives}
    lineage = sorted((s for s in snapshots if s.on_selected_lineage), key=lambda s: s.sequence)
    facts: list[EvidenceFact] = []
    previous: tuple[ExperimentStateSnapshot, dict, dict] | None = None
    for snapshot in lineage:
        classified = snapshot_classification(problem, snapshot)
        if classified is None:
            continue
        classes, base = classified
        origin = next(
            (
                {"state_id": earlier.state_id, "sequence": earlier.sequence, "solution_index": index}
                for earlier in reversed(lineage)
                if earlier.sequence < snapshot.sequence
                for index, result in enumerate(earlier.solver_results)
                if _same_point(base, result.optimal_objectives)
            ),
            None,
        )
        value: dict[str, Any] = {
            "state_id": snapshot.state_id,
            "sequence": snapshot.sequence,
            "classification": classes,
            "base_point": base,
            "base_point_from": origin,
            "objective_names": names,
            "previous_state_id": None,
            "previous_sequence": None,
            "class_changes": {},
            "level_changes": {},
            "base_point_changed": None,
        }
        if previous is not None:
            before, before_classes, before_base = previous
            value["previous_state_id"] = before.state_id
            value["previous_sequence"] = before.sequence
            value["class_changes"] = {
                symbol: {"from": before_classes[symbol], "to": entry}
                for symbol, entry in classes.items()
                if before_classes[symbol]["class"] != entry["class"]
            }
            value["level_changes"] = {
                symbol: [before_classes[symbol]["level"], entry["level"]]
                for symbol, entry in classes.items()
                if before_classes[symbol]["class"] == entry["class"]
                and before_classes[symbol]["level"] != entry["level"]
            }
            value["base_point_changed"] = not _same_point(base, before_base)
        facts.append(
            EvidenceFact(
                evidence_id=f"experiment-state-{snapshot.state_id}-preference-change",
                kind="preference_change",
                value=value,
                source={"state_id": snapshot.state_id, "field": "derived.classification_history"},
            )
        )
        previous = (snapshot, classes, base)
    return facts


# --- Rendering (server-written reasons) --------------------------------------------------------------


def _fmt(value: float | None) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "the level you set"


def _class_phrase(entry: dict[str, Any]) -> str:
    return _CLASS_PHRASES[entry["class"]].format(level=_fmt(entry["level"]))


def render_base_point_origin(change: "EvidenceFact") -> str:
    """The earlier solution the decision maker classified in this iteration."""
    origin = change.value["base_point_from"]
    return (
        f"The solution you classified in this iteration is solution {origin['solution_index'] + 1} from step "
        f"{origin['sequence']}, so this solution differs from it as your classification asked."
    )


def render_classification_change(change: "EvidenceFact") -> str:
    """How the classification and the classified solution changed between two iterations."""
    v = change.value
    names = v["objective_names"]
    parts = []
    for symbol, change_ in v["class_changes"].items():
        parts.append(
            f"{names.get(symbol, symbol)} from {_class_phrase(change_['from'])} to {_class_phrase(change_['to'])}"
        )
    for symbol, (old, new) in v["level_changes"].items():
        parts.append(f"the level for {names.get(symbol, symbol)} from {_fmt(old)} to {_fmt(new)}")
    step, before = v["sequence"], v["previous_sequence"]
    if parts:
        text = f"Between step {before} and step {step}, your classification changed: " + "; ".join(parts) + "."
    else:
        text = f"Your classification was the same in step {before} and step {step}."
    if v["base_point_changed"]:
        text += f" You also classified a different solution in step {step} than in step {before}."
    elif v["base_point_changed"] is False:
        text += " You classified the same solution in both steps."
    return text


def render_history_outcome(comparison: "EvidenceFact") -> str:
    """Which objectives are better and worse in the selected solution than in the earlier one."""
    v = comparison.value
    names = v.get("objective_names", {})

    def listed(symbols: list[str]) -> str:
        labels = [names.get(symbol, symbol) for symbol in symbols]
        return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]

    pieces = []
    if v["selected_better_objectives"]:
        pieces.append(f"better on {listed(v['selected_better_objectives'])}")
    if v["selected_worse_objectives"]:
        pieces.append(f"worse on {listed(v['selected_worse_objectives'])}")
    outcome = " and ".join(pieces) or "equal on every objective"
    return (
        f"Compared with solution {v['other_solution_index'] + 1} from step {v['other_sequence']}, the selected "
        f"solution is {outcome}."
    )
