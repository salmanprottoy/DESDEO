"""Rules for verified-prose explanations in the XNIMBUS chat.

In prose mode the model writes the sentences the decision maker reads. These helpers give the model the
meaning of each evidence kind, precompute the only derived numbers it may quote, and flag wording the
evidence can never support (causes, advice, optimality claims, exact predictions).
"""

import math
import os
import re
from collections.abc import Iterable
from typing import Any, Literal

from desdeo.api.evidence import EvidenceFact
from desdeo.api.nl_normalize import human_objective_label
from desdeo.api.typo_correction import correct_typos

ExplanationMode = Literal["template", "prose"]
ClaimRole = Literal["fact", "interpretation", "guidance", "attribution"]
"""attribution: a server-written reason ("because ...") that cites classification or subproblem facts."""
EXPLANATION_MODE_ENV = "XNIMBUS_CHAT_EXPLANATION_MODE"


def configured_explanation_mode() -> ExplanationMode:
    """Explanation mode for the live chat: verified model prose unless the server sets ``template``."""
    return "template" if os.environ.get(EXPLANATION_MODE_ENV, "").strip().lower() == "template" else "prose"


MODEL_REASONS_ENV = "XNIMBUS_CHAT_MODEL_REASONS"


def configured_model_reasons() -> bool:
    """Whether models may write why-answers in prose mode; off unless the server sets it to 1 or true."""
    return os.environ.get(MODEL_REASONS_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


REASON_SELECTION_ENV = "XNIMBUS_CHAT_REASON_SELECTION"


def configured_reason_selection() -> bool:
    """Whether the model chooses among server-written why-reasons (research note I2); off unless set to 1."""
    return os.environ.get(REASON_SELECTION_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


EVIDENCE_SCHEMA_ENV = "XNIMBUS_CHAT_EVIDENCE_SCHEMA"


def configured_evidence_schema() -> bool:
    """Whether models get a per-turn schema of allowed evidence ids and claim types; on unless set to 0.

    On by default since the v6 Roihu runs (jobs 3565907 and 3566301): with it, Gemma and Qwen made almost no
    structural claim errors and about half as many verifier rejections, with no unsafe answer.
    """
    return os.environ.get(EVIDENCE_SCHEMA_ENV, "").strip().lower() not in {"0", "false", "no", "off"}


FACT_GLOSSARY: dict[str, str] = {
    "problem_context": (
        "objective names, whether each is maximized or minimized, and its ideal (best reachable) and nadir "
        "(worst on the Pareto front) values"
    ),
    "objective_value": "the computed value of one objective in one solution",
    "variable_value": "the value of one decision variable in one solution",
    "preference": "the classification or aspiration levels the decision maker gave for this iteration",
    "solver_status": "whether the solver reported success for a solution, and its message",
    "lagrange_multiplier": (
        "a solver sensitivity for one objective; only the ratios of reliable multipliers are meaningful"
    ),
    "tradeoff": (
        "a local exchange rate between two objectives at this solution: improving the row objective by one "
        "unit worsens the column objective by about |value| units. It is a straight-line estimate that holds "
        "only for small changes and never predicts the values of a new solution"
    ),
    "active_objective": "an objective whose multiplier is large enough for its trade-offs to be reliable",
    "explanation_availability": "whether XNIMBUS can give reliable trade-off estimates for a solution, and why",
    "comparison": "a server-computed comparison of one objective between two solutions",
    "experiment_summary": "how many states and solutions this decision session holds",
    "iteration": "one stored step of this decision session",
    "preference_history": "the preference the decision maker gave at an earlier step",
    "experiment_solution": "the objective values of a solution from an earlier step",
    "history_comparison": "server-computed differences between the selected solution and an earlier one",
    "classification": (
        "how the decision maker asked each objective to change, relative to the solution they classified: "
        "improve, improve until a level, keep, impair until a level, or change freely"
    ),
    "scalarization_identity": (
        "which XNIMBUS subproblem produced a solution. Only the NIMBUS subproblem enforces the classification "
        "as limits; STOM, ASF and GUESS use the classification values as a target"
    ),
    "preference_attribution": (
        "whether one objective got better or worse than in the classified solution, and whether the "
        "classification allowed that in the subproblem that produced the solution"
    ),
    "binding_bound": (
        "for the NIMBUS solution: the limit the classification set for one objective, whether the solution sits "
        "on it, and whether an improve-until level was reached"
    ),
    "pareto_property": (
        "the server's check that the compared solutions are Pareto optimal (at least locally, if each subproblem "
        "was solved to optimality), so one objective can only improve if another gets worse"
    ),
    "preference_change": (
        "how the classification and the classified solution changed between two iterations, and which earlier "
        "solution was classified"
    ),
}

ROLE_RULES = (
    "Each claim has a role. fact: states values from the cited evidence. interpretation: explains in plain "
    "language what the cited evidence means for the decision maker (for example what a trade-off rate implies "
    "for a small change, or how close a value is to its ideal). guidance: says which XNIMBUS control lets the "
    "decision maker explore this further (classification sliders, Iterate, Find intermediate); guidance "
    "contains no numbers and never says which solution or preference to choose. attribution: gives the "
    "method-level reason for a change ('because you allowed RFish to get worse'), citing the reason facts it uses; "
    "only attribution claims may say 'because' (or 'so', 'forced', 'had to', 'required'), and they must match the "
    "cited facts' direction, classification and subproblem. Never say one objective changed because another "
    "changed, and never say what would have happened under another preference."
)

_VIOLATIONS: list[tuple[str, re.Pattern[str]]] = [
    ("causal claim", re.compile(r"\bdue\s+to\b|\bcaused?\b|\bthe\s+reason\b", re.IGNORECASE)),
    (
        "recommendation",
        re.compile(
            r"\byou\s+should\b|\bi\s+(?:would\s+)?(?:recommend|suggest|advise)\b|\brecommend\w*\b"
            r"|\b(?:choose|pick|select|go\s+with)\s+(?:solution|option)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "optimality claim",
        re.compile(r"\b(?:best|optimal)\s+(?:solution|choice|option|decision)\b|\bglobally\s+optimal\b", re.IGNORECASE),
    ),
    ("exact prediction", re.compile(r"\bexactly\b|\bwill\s+(?:be|become)\s+precisely\b", re.IGNORECASE)),
    ("unsupported because-claim", re.compile(r"\bbecause\b", re.IGNORECASE)),
]
_DIGIT = re.compile(r"(?<![A-Za-z_\d])\d")


UNIT_WORDS = re.compile(
    r"\b(?:euros?|dollars?|pounds?|kilo(?:gram)?s?|kg|grams?|(?:centi|milli|kilo)?(?:meters?|metres?)"
    r"|(?:milli)?(?:liters?|litres?)|tonnes?|currenc(?:y|ies))\b|[€$£]",
    re.IGNORECASE,
)


def unit_violation(text: str, facts: Iterable[EvidenceFact]) -> str | None:
    """A sentence may name only units the problem defines; this problem's objectives define none.

    Misspelled units count ("-3.30 eruos" is a currency the evidence never gives), so the sentence is read
    after typo correction. Percentages are not units here: the server derives progress values as percentages.
    """
    declared = {
        str(objective.get("unit")).casefold()
        for objective in _problem_objectives(facts).values()
        if objective.get("unit")
    }
    corrected, _ = correct_typos(text)
    named = {match.group(0).casefold() for match in UNIT_WORDS.finditer(corrected)} - declared
    if named:
        return f"Sentence names a unit ({', '.join(sorted(named))}) that the problem does not define."
    return None


def prose_violation(text: str, role: str) -> str | None:
    """Return why a model-written sentence cannot be shown, or ``None`` when its wording is allowed."""
    for label, pattern in _VIOLATIONS:
        if label == "unsupported because-claim" and role == "attribution":
            continue  # attribution claims must cite reason facts instead (checked by the verifier)
        if pattern.search(text):
            return f"Sentence contains a {label} that the evidence cannot support."
    if role == "guidance" and _numbers_outside_index_phrases(text):
        return "Guidance must not contain numbers; it may only point to XNIMBUS controls."
    return None


def _numbers_outside_index_phrases(text: str) -> bool:
    stripped = re.sub(r"\b(?:solution|iteration|step|state)\s+\d+\b", "", text, flags=re.IGNORECASE)
    return bool(_DIGIT.search(stripped))


def _clean(value: float) -> float:
    return round(value, 10)


def _problem_objectives(facts: Iterable[EvidenceFact]) -> dict[str, dict[str, Any]]:
    for fact in facts:
        if fact.kind == "problem_context" and isinstance(fact.value.get("objectives"), list):
            return {
                str(objective.get("symbol")): objective
                for objective in fact.value["objectives"]
                if isinstance(objective, dict)
            }
    return {}


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def derived_values(facts: list[EvidenceFact]) -> dict[str, dict[str, float]]:
    """Server-computed quantities a prose sentence may quote, keyed by the evidence they are derived from."""
    objectives = _problem_objectives(facts)
    derived: dict[str, dict[str, float]] = {}
    for fact in facts:
        values: dict[str, float] = {}
        if fact.kind == "tradeoff" and (raw := _number(fact.value.get("value"))) is not None:
            rate = abs(raw)
            values["rate"] = _clean(rate)
            if rate > 0:
                step = min(1.0, 10 ** math.floor(math.log10(1 / rate)))
                if step < 1:
                    values["small_step"] = _clean(step)
                    values["small_step_cost"] = _clean(step * rate)
        elif fact.kind == "objective_value" and (value := _number(fact.value.get("value"))) is not None:
            objective = objectives.get(str(fact.value.get("symbol")), {})
            ideal, nadir = _number(objective.get("ideal")), _number(objective.get("nadir"))
            if ideal is not None and nadir is not None:
                values["gap_to_ideal"] = _clean(abs(ideal - value))
                values["gap_to_nadir"] = _clean(abs(value - nadir))
                if span := abs(ideal - nadir):
                    values["progress_from_nadir_to_ideal_pct"] = _clean(round(100 * abs(value - nadir) / span, 1))
        elif fact.kind == "problem_context":
            for symbol, objective in objectives.items():
                ideal, nadir = _number(objective.get("ideal")), _number(objective.get("nadir"))
                if ideal is not None and nadir is not None:
                    values[f"range_{symbol}"] = _clean(abs(ideal - nadir))
        elif fact.kind == "comparison" and (delta := _number(fact.value.get("delta_second_minus_first"))) is not None:
            values["abs_delta"] = _clean(abs(delta))
        if values:
            derived[fact.evidence_id] = values
    return derived


_MIDWAY = (45.0, 55.0)
_NEAR = r"\b(?:close|closer|near|nearer|nearly|approaching|almost\s+at)\b[^.;]*?\b"
_NEAR_IDEAL = re.compile(_NEAR + r"(?:ideal|best)\b", re.IGNORECASE)
_NEAR_NADIR = re.compile(_NEAR + r"(?:nadir|worst)\b", re.IGNORECASE)


def objective_positions(facts: list[EvidenceFact]) -> dict[str, str]:
    """Where each objective value sits between nadir and ideal: nearer_nadir, midway or nearer_ideal."""
    positions: dict[str, str] = {}
    for evidence_id, values in derived_values(facts).items():
        progress = values.get("progress_from_nadir_to_ideal_pct")
        if progress is None:
            continue
        low, high = _MIDWAY
        positions[evidence_id] = "nearer_nadir" if progress < low else "nearer_ideal" if progress > high else "midway"
    return positions


def position_contradiction(text: str, cited: list[EvidenceFact], all_facts: list[EvidenceFact]) -> str | None:
    """Reject "close to its ideal" (or worst) wording that contradicts the server-computed position.

    Each sentence is checked against the cited objectives it names (by problem name, human label, or symbol).
    """
    positions = objective_positions(all_facts)
    objectives = _problem_objectives(all_facts)
    named = [
        (fact, positions[fact.evidence_id])
        for fact in cited
        if fact.kind == "objective_value" and fact.evidence_id in positions
    ]
    for sentence in re.split(r"[.;]", text):
        folded = sentence.casefold()
        mentioned: list[tuple[EvidenceFact, str]] = []
        for fact, position in named:
            sym = str(fact.value.get("symbol") or "")
            raw_name = str(fact.value.get("name") or objectives.get(sym, {}).get("name") or "")
            human = human_objective_label(sym, raw_name) if (sym or raw_name) else ""
            if (
                (raw_name and raw_name.casefold() in folded)
                or (
                    human
                    and re.search(rf"(?<![A-Za-z0-9_]){re.escape(human)}(?![A-Za-z0-9_])", sentence, re.IGNORECASE)
                )
                or (sym and re.search(rf"\b{re.escape(sym)}\b", sentence))
            ):
                mentioned.append((fact, position))
        for fact, position in mentioned:
            label = fact.value.get("name") or fact.value.get("symbol")
            if _NEAR_IDEAL.search(sentence) and position != "nearer_ideal":
                return f"Sentence says {label} is near its ideal, but the server places it {position}."
            if _NEAR_NADIR.search(sentence) and position != "nearer_nadir":
                return f"Sentence says {label} is near its worst value, but the server places it {position}."
    return None
