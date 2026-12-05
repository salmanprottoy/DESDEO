"""Plain-language sentences for the server-written (template and fallback) chat answers.

Every number comes from the cited facts, rounded for reading: two decimals from 1 upwards, three
significant digits below 1, and enough decimals that two compared values never look the same. Signed
differences keep their sign so the number check can match them to the evidence. The wording avoids the
words the prose rules ban (causes, recommendations), so the same sentences pass the verifier in both modes.
"""

from collections.abc import Iterable

from desdeo.api.evidence import EvidenceFact

_KIND_TEXT = {
    "xnimbus.initialize": "the starting solution",
    "xnimbus.solve_candidates": "a classification you solved",
    "xnimbus.intermediate": "a search for intermediate solutions",
    "xnimbus.save": "saved solutions",
}

_UNAVAILABLE_TEXT = {
    "actual_solver_unknown": (
        "the chat does not know which solver produced it, so it does not turn the solver's multipliers into "
        "trade-off estimates"
    ),
    "no_reliable_tradeoffs": "no objective has a multiplier large enough to give a reliable estimate",
    "missing_lagrange_multipliers": "the solver returned no Lagrange multipliers for it",
    "effective_multipliers_unavailable": "its multipliers could not be converted into trade-off estimates",
}


def num(value: object) -> str:
    """A number rounded for reading; non-numbers are shown as text."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return str(value)
    size = abs(value)
    if size == 0:
        return "0"
    if size >= 0.9995:  # noqa: PLR2004 - .3g would round these to a bare "1"
        return f"{value:.2f}"
    if size >= 0.001:  # noqa: PLR2004 - below this, .3g would switch to scientific notation
        return f"{value:.3g}"
    return f"{value:.6f}"


def signed(value: object) -> str:
    """A difference with its sign, e.g. ``+0.065`` or ``-1.00``."""
    text = num(value)
    return f"+{text}" if isinstance(value, (int, float)) and value > 0 else text


def pair(first: object, second: object) -> tuple[str, str]:
    """Two values with enough decimals (up to 6) that a real difference stays visible."""
    if not all(isinstance(v, (int, float)) for v in (first, second)):
        return num(first), num(second)
    a, b = num(first), num(second)
    for digits in range(2, 7):
        if a != b:
            break
        a, b = f"{first:.{digits}f}", f"{second:.{digits}f}"
    return a, b


def names_from(facts: Iterable[EvidenceFact]) -> dict[str, str]:
    """Objective symbol to problem name, from the problem context or the facts themselves."""
    names: dict[str, str] = {}
    for fact in facts:
        v = fact.value
        if fact.kind == "problem_context":
            for objective in v.get("objectives") or []:
                if isinstance(objective, dict) and objective.get("name"):
                    names[str(objective["symbol"])] = str(objective["name"])
        elif isinstance(v.get("objective_names"), dict):
            names.update({str(k): str(n) for k, n in v["objective_names"].items()})
        for prefix in ("", "row_", "column_"):
            symbol, name = v.get(f"{prefix}symbol"), v.get(f"{prefix}name")
            if isinstance(symbol, str) and isinstance(name, str) and name:
                names.setdefault(symbol, name)
    return names


def _name(symbol: object, names: dict[str, str]) -> str:
    return names.get(str(symbol), str(symbol))


def _and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items) or "none"
    return ", ".join(items[:-1]) + " and " + items[-1]


def _solution(fact: EvidenceFact) -> str:
    index = fact.source.get("solution_index")
    return f"solution {index + 1}" if isinstance(index, int) else "this solution"


def _values(values: object, names: dict[str, str]) -> str:
    if not isinstance(values, dict) or not values:
        return "no values"
    return _and([f"{_name(symbol, names)} {num(value)}" for symbol, value in values.items()])


def render(claim_type: str, facts: list[EvidenceFact], all_facts: Iterable[EvidenceFact] = ()) -> str | None:
    """Sentences for one claim, or ``None`` for claim types rendered elsewhere."""
    names = names_from([*all_facts, *facts])
    renderer = _RENDERERS.get(claim_type)
    return renderer(facts, names) if renderer else None


def _objective_values(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    by_solution: dict[str, list[str]] = {}
    for fact in facts:
        by_solution.setdefault(_solution(fact), []).append(
            f"{_name(fact.value.get('symbol'), names)} is {num(fact.value.get('value'))}"
        )
    return " ".join(f"In {solution}, {_and(parts)}." for solution, parts in by_solution.items())


def _variable_values(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    del names
    by_solution: dict[str, list[str]] = {}
    bound_notes: dict[str, list[str]] = {}
    for fact in facts:
        solution = _solution(fact)
        v = fact.value
        label = str(v.get("name") or v.get("symbol"))
        symbol = str(v.get("symbol") or label)
        shown = f"{label} ({symbol})" if label != symbol else label
        lower, upper = v.get("lowerbound"), v.get("upperbound")
        bounds = (
            f" (range {num(lower)} to {num(upper)})"
            if isinstance(lower, (int, float)) and isinstance(upper, (int, float))
            else ""
        )
        by_solution.setdefault(solution, []).append(f"{shown} is {num(v.get('value'))}{bounds}")
        if v.get("at_bound") in {"lower", "upper"}:
            bound_notes.setdefault(solution, []).append(
                f"{shown} is at its {v['at_bound']} bound ({num(v.get('value'))})"
            )
    sentences: list[str] = []
    for solution, parts in by_solution.items():
        base = f"In {solution}, the decision inputs are {_and(parts)}."
        if notes := bound_notes.get(solution):
            base += f" Note: {_and(notes)}."
        sentences.append(base)
    return " ".join(sentences)


def _comparison(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    sentences = []
    for fact in facts:
        v = fact.value
        first, second, better = (
            v.get("first_solution_index"),
            v.get("second_solution_index"),
            v.get("better_solution_index"),
        )
        if not isinstance(first, int) or not isinstance(second, int):
            raise TypeError("Comparison evidence is missing solution indices.")
        a, b = pair(v.get("first_value"), v.get("second_value"))
        verdict = "they are equal" if better is None else f"solution {better + 1} is better"
        sentences.append(
            f"{_name(v.get('symbol'), names)} is {a} in solution {first + 1} and {b} in solution {second + 1} "
            f"(a change of {signed(v.get('delta_second_minus_first'))}), so {verdict}."
        )
    return " ".join(sentences) + _direction_note(facts, names)


def _direction_note(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    goals = {bool(fact.value.get("maximize", True)) for fact in facts}
    if len(goals) == 1:
        subject = "this objective" if len(facts) == 1 else "these objectives"
        return f" For {subject}, {'higher' if goals.pop() else 'lower'} is better."
    lower = [_name(fact.value.get("symbol"), names) for fact in facts if not fact.value.get("maximize", True)]
    return f" Lower is better for {_and(lower)}; higher is better for the others."


def _problem(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    del names
    v = facts[0].value
    parts = []
    for objective in v.get("objectives") or []:
        if not isinstance(objective, dict):
            continue
        goal = "maximized" if objective.get("maximize") else "minimized"
        parts.append(
            f"{objective.get('name') or objective.get('symbol')} is {goal} (ideal {num(objective.get('ideal'))}, "
            f"nadir {num(objective.get('nadir'))})"
        )
    title = v.get("name") or "This problem"
    return (
        f"{title}: {'; '.join(parts)}. The ideal is the best value each objective can reach on its own, and the "
        "nadir is its worst value among the Pareto optimal solutions."
    )


def _preference(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    return " ".join(_preference_text(fact.value, names) for fact in facts)


def _preference_text(v: object, names: dict[str, str], step: str = "") -> str:
    if not isinstance(v, dict):
        return f"Your recorded preference{step} is {v}."
    parts = []
    if isinstance(v.get("aspiration_levels"), dict):
        parts.append(f"you set the aspiration levels to {_values(v['aspiration_levels'], names)}")
    if isinstance(v.get("current_objectives"), dict):
        parts.append(f"the solution you classified had {_values(v['current_objectives'], names)}")
    others = {k: val for k, val in v.items() if k not in {"aspiration_levels", "current_objectives"} and val}
    parts.extend(f"{key.replace('_', ' ')}: {val}" for key, val in others.items())
    if not parts:
        return f"Your preference{step} is empty."
    # One sentence per part: the aspiration levels, then the classified solution (I9: shorter sentences).
    rest = "".join(f" {part[0].upper()}{part[1:]}." for part in parts[1:])
    return f"In your preference{step}, {parts[0]}.{rest}"


def _solver_status(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    del names
    sentences = []
    for fact in facts:
        message = fact.value.get("message")
        if fact.value.get("success"):
            # The raw solver message stays in the cited fact (shown with the answer's sources), not the sentence.
            sentences.append(f"The solver reported success for {_solution(fact)}.")
        else:
            detail = f" Its message was: {message}" if message else ""
            sentences.append(
                f"The solver did not report success for {_solution(fact)}, so its values may not be optimal.{detail}"
            )
    return " ".join(sentences)


def _by_solution(facts: list[EvidenceFact]) -> dict[str, list[EvidenceFact]]:
    grouped: dict[str, list[EvidenceFact]] = {}
    for fact in facts:
        grouped.setdefault(_solution(fact), []).append(fact)
    return grouped


def _multiplier(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    sentences = []
    for solution, group in _by_solution(facts).items():
        used = [
            f"{_name(f.value.get('symbol'), names)} {num(f.value.get('value'))}"
            for f in group
            if f.value.get("reliable_for_tradeoffs")
        ]
        unused = [
            f"{_name(f.value.get('symbol'), names)} {num(f.value.get('value'))}"
            for f in group
            if not f.value.get("reliable_for_tradeoffs")
        ]
        text = f"In {solution}, the Lagrange multipliers are {_and(used + unused)}."
        names_of = [_name(f.value.get("symbol"), names) for f in group]
        used_names = [n for n, f in zip(names_of, group, strict=True) if f.value.get("reliable_for_tradeoffs")]
        unused_names = [n for n, f in zip(names_of, group, strict=True) if not f.value.get("reliable_for_tradeoffs")]
        if used_names:
            text += f" The trade-off estimates use those of {_and(used_names)}."
        if unused_names:
            text += f" Those of {_and(unused_names)} are not used for trade-off estimates."
        sentences.append(text)
    return " ".join(sentences)


def _tradeoff(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    sentences = []
    for solution, group in _by_solution(facts).items():
        parts = []
        for f in group:
            row, column = _name(f.value.get("row_symbol"), names), _name(f.value.get("column_symbol"), names)
            value = f.value.get("value")
            # Negative entries (the usual case) mean the column objective gets worse, whatever its direction.
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 0:
                parts.append(f"improving {row} by one unit makes {column} worse by about {num(-value)} units")
            else:
                parts.append(f"the estimate for improving {row} against {column} is {num(value)}")
        sentences.append(f"In {solution}, {_and(parts)}.")
    return " ".join(sentences) + (
        " These are local estimates from the solver's Lagrange multipliers: they hold for small changes and do "
        "not predict the values of a new solution."
    )


def _active(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    by_solution: dict[str, list[str]] = {}
    for fact in facts:
        label = _name(fact.value.get("symbol"), names)
        if label not in by_solution.setdefault(_solution(fact), []):
            by_solution[_solution(fact)].append(label)
    return " ".join(
        f"In {solution}, the active objective{'s are' if len(labels) > 1 else ' is'} {_and(labels)}."
        for solution, labels in by_solution.items()
    )


def _availability(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    v, solution = facts[0].value, _solution(facts[0])
    if v.get("available"):
        missing = [_name(symbol, names) for symbol in v.get("unreliable_or_inactive_objectives") or []]
        rest = f" There is no reliable estimate for {_and(missing)}." if missing else ""
        return f"XNIMBUS has reliable local trade-off estimates for {solution}.{rest}"
    reason = _UNAVAILABLE_TEXT.get(str(v.get("reason")), str(v.get("reason")).replace("_", " "))
    return f"The chat has no reliable trade-off estimates for {solution}: {reason}."


def _summary(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    del names
    v = facts[0].value
    return (
        f"This session has {v.get('state_count')} saved steps with {v.get('solution_count')} solutions in total. "
        f"You are looking at solution {int(v.get('selected_solution_index', 0)) + 1} of the selected step."
    )


def _iteration(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    del names
    sentences = []
    for fact in facts:
        v = fact.value
        kind = _KIND_TEXT.get(str(v.get("kind")), str(v.get("kind")).replace("_", " "))
        branch = "" if v.get("on_selected_lineage") else " It is on a branch you did not continue."
        sentences.append(f"Step {v.get('sequence')} is {kind}, with {v.get('solution_count')} solutions.{branch}")
    return " ".join(sentences)


def _preference_history(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    return " ".join(
        _preference_text(fact.value.get("preference"), names, step=f" in step {fact.value.get('sequence')}")
        for fact in facts
    )


def _experiment_solution(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    return " ".join(
        f"In step {fact.value.get('sequence')}, solution {int(fact.value.get('solution_index', 0)) + 1} had "
        f"{_values(fact.value.get('objective_values'), names)}."
        for fact in facts
    )


def _history_comparison(facts: list[EvidenceFact], names: dict[str, str]) -> str:
    sentences = []
    for fact in facts:
        v = fact.value
        deltas = v.get("objective_deltas_selected_minus_other") or {}

        def listed(key: str, v=v, deltas=deltas) -> list[str]:
            return [f"{_name(s, names)} ({signed(deltas.get(s))})" for s in v.get(key) or []]

        parts = []
        if better := listed("selected_better_objectives"):
            parts.append(f"better on {_and(better)}")
        if worse := listed("selected_worse_objectives"):
            parts.append(f"worse on {_and(worse)}")
        if equal := [_name(s, names) for s in v.get("equal_objectives") or []]:
            parts.append(f"equal on {_and(equal)}")
        other = f"solution {int(v.get('other_solution_index', 0)) + 1} from step {v.get('other_sequence')}"
        sentences.append(
            f"Compared with {other}, this solution is {'; '.join(parts) or 'unchanged'} (changes are this solution "
            "minus the other)."
        )
    return " ".join(sentences)


_RENDERERS = {
    "objective_value": _objective_values,
    "variable_value": _variable_values,
    "comparison": _comparison,
    "problem_context": _problem,
    "preference": _preference,
    "solver_status": _solver_status,
    "lagrange_multiplier": _multiplier,
    "tradeoff": _tradeoff,
    "active_objective": _active,
    "explanation_availability": _availability,
    "experiment_summary": _summary,
    "iteration": _iteration,
    "preference_history": _preference_history,
    "experiment_solution": _experiment_solution,
    "history_comparison": _history_comparison,
}
