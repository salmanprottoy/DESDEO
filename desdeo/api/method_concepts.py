"""Server-written answers to "how does the method work" and "what does this term mean" (research note I7).

These are the "How (global)" questions of the XAI Question Bank (Liao, Gruen & Miller, CHI 2020). The rules
answered none of them: "How does NIMBUS work?" went to the model with no evidence about the method, and "What
does impair until mean?" got an unrelated trade-off sentence. The texts follow DESDEO's own definitions
(``desdeo/mcdm/nimbus.py``: the classification classes and the NIMBUS, STOM, ASF and GUESS subproblems) and the
fact glossary the model already sees (``grounded_prose.FACT_GLOSSARY``). Each answer cites the facts of this
session it describes, so it is checked and audited like any other answer. A question that names an objective or
a solution asks about values, not a definition, and is left to the other routes.
"""

import re
from dataclasses import dataclass

from desdeo.api.evidence import EvidenceContext, EvidenceFact

_CUE = re.compile(
    r"\bwhat\s+(?:is|are|does|do)\b|\bwhat's\b|\bmean(?:s|ing|t)?\b|\bexplain\b|\bdefin(?:e|ition)\b"
    r"|\bdifference\s+between\b|\bhow\s+(?:does|do|did|is|are|were)\b.*\b(?:work|comput|find|found|generat|"
    r"produc|calculat|choos|chosen|made|make)\w*",
    re.IGNORECASE,
)
# For terms that also name values ("What is the trade-off?" asks for the value): only "a"/"an", "mean", "explain".
_STRICT_CUE = re.compile(
    r"\bwhat(?:\s+is|\s+are|'s)\s+(?:a|an)\b|\bmean(?:s|ing|t)?\b|\bexplain\b|\bdefin(?:e|ition)\b"
    r"|\bdifference\s+between\b|\bhow\s+(?:does|do|is|are)\b.*\b(?:work|comput|calculat)\w*",
    re.IGNORECASE,
)
_NAMES_A_SOLUTION = re.compile(
    r"\bsolutions?\s+(?:\d+|one|two|three|four)\b|\b(?:this|that|the\s+current|my)\s+(?:solution|result)\b"
    # The session's own preference or a solution named by its subproblem ("the ASF solution")
    r"|\b(?:my|i\s+gave|i\s+set)\b.*\b(?:classification|preference|aspiration|reservation)|\b(?:classification|"
    r"preference|aspiration|reservation)s?\b.*\bi\s+(?:gave|set|chose|made)\b|\b(?:nimbus|stom|asf|guess)\s+"
    r"(?:and\s+(?:nimbus|stom|asf|guess)\s+)?solutions?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Concept:
    """One term or question about the method, its server-written answer and the fact kinds it describes."""

    name: str
    pattern: re.Pattern[str]
    text: str
    kinds: tuple[str, ...]
    strict: bool = False
    """Needs a definitional cue, because the term also names values of this session."""


CONCEPTS: tuple[Concept, ...] = (
    Concept(
        "subproblems",
        re.compile(r"\bstom\b|\basf\b|\bguess\b|\bscalari[sz]ations?\b|\bsub-?problems?\b", re.IGNORECASE),
        "Each solution comes from one subproblem built from your classification. The NIMBUS subproblem "
        "treats the classification as limits, so no objective gets worse than you allowed. STOM, ASF and GUESS "
        "use the classification values only as a target, so their solutions can cross those limits. That is "
        "why one classification can give several different solutions.",
        ("scalarization_identity",),
    ),
    Concept(
        "method",
        re.compile(
            r"\bx?nimbus\b(?!\s+(?:sub-?problem|scalari[sz]ation))|\bthe\s+method\b|\bthis\s+method\b"
            r"|\bsolutions?\b.*\b(?:comput|found|generat|produc|calculat|chosen|made)\w*"
            r"|\b(?:comput|find|generat|produc|calculat)\w*\b.*\bsolutions\b",
            re.IGNORECASE,
        ),
        "XNIMBUS is an interactive method based on NIMBUS. You classify the objectives of a solution: which "
        "should improve, improve until a level, stay as they are, may get worse until a level, or may change "
        "freely. From that classification it solves up to four subproblems (NIMBUS, STOM, ASF and GUESS), each "
        "giving one new solution. You compare them, choose one and classify again until you are satisfied.",
        # One claim cites one kind of fact; the classification is what the answer is about.
        ("classification",),
    ),
    Concept(
        "classification",
        re.compile(
            r"\bimprove\s+(?:until|freely)\b|\bimpair\s+until\b|\bkeep\s+constant\b|\bchange\s+freely\b"
            r"|\bclassif(?:y|ying|ied|ication|ications)\b|\baspiration\b|\breservation\b",
            re.IGNORECASE,
        ),
        "The classification says how each objective may change from the solution you classified. Improve "
        "freely: make it as good as possible. Improve until: improve it towards the level you give, the "
        "aspiration level. Keep constant at: do not let it get worse than its current value. Impair until: "
        "let it get worse, but not past the level you give, the reservation level. Change freely: no limit in "
        "either direction. NIMBUS "
        "needs at least one objective to improve and at least one that is allowed to get worse.",
        ("classification",),
        strict=True,
    ),
    Concept(
        "pareto",
        re.compile(r"\bpareto\b|\bnon-?dominated\b|\befficient\s+solutions?\b", re.IGNORECASE),
        "A solution is Pareto optimal when no objective can be improved without making another one worse. The "
        "XNIMBUS solutions are Pareto optimal, at least locally, when each subproblem is solved to optimality.",
        ("pareto_property",),
    ),
    Concept(
        "ideal_nadir",
        re.compile(r"\bideal\b|\bnadir\b", re.IGNORECASE),
        "The ideal value of an objective is the best value it can reach among the solutions that are Pareto "
        "optimal, and the nadir value is the worst; the nadir is often an estimate. Together they show roughly "
        "the range the objective's value can take in such solutions.",
        ("problem_context",),
        strict=True,
    ),
    Concept(
        "impact_analysis",
        re.compile(r"\bimpact\s+analysis\b|\btrade-?off\s+rank\w*|\bminor\s+trade-?offs?\b", re.IGNORECASE),
        "Impact analysis ranks objectives by their local KKT multiplier magnitudes at the current solution: "
        "active objectives influence local trade-offs, while inactive ones have little impact here. Trade-off "
        "ranking orders the remaining active objectives from strongest to weakest impairment (strong, moderate, "
        "or slight) when improving a chosen target objective by one unit.",
        ("explanation_availability",),
        strict=True,
    ),
    Concept(
        "tradeoffs",
        re.compile(r"\btrade-?offs?\b|\b(?:lagrange\s+)?multipliers?\b|\bactive\s+objectives?\b", re.IGNORECASE),
        "A trade-off estimate is a local exchange rate between two objectives at one solution: improving one "
        "by a unit makes the other worse by about that many units. It is a straight-line estimate that holds "
        "only for small changes and does not predict a new solution. XNIMBUS computes it from the solver's "
        "Lagrange multipliers and shows it only for active objectives, whose multipliers are large enough "
        "to be reliable.",
        ("explanation_availability",),
        strict=True,
    ),
)


def concept_answer(
    message: str, context: EvidenceContext, *, names_an_objective: bool
) -> tuple[Concept, list[EvidenceFact]] | None:
    """The concept a definitional question asks about and the session facts it cites, or ``None``."""
    if names_an_objective or not _CUE.search(message) or _NAMES_A_SOLUTION.search(message):
        return None
    for concept in CONCEPTS:
        if not concept.pattern.search(message) or (concept.strict and not _STRICT_CUE.search(message)):
            continue
        # Without this session's facts of that kind (no classification yet) there is nothing to cite.
        cited = [fact for fact in context.facts if fact.kind in concept.kinds]
        return (concept, cited) if cited else None
    return None
