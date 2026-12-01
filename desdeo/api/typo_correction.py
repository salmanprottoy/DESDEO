"""Correct misspelled domain words before the XNIMBUS chat routes a question.

Intent routing and the refusal rules are regular expressions, so "what is the trafeoff rate?" used to miss the
trade-off route. Words that are within a small edit distance of a domain term (or of an objective name from the
problem) and start with the same letter are replaced by that term. Only words that are not themselves domain or
common words are touched, and the caller keeps the original text whenever it already triggers a refusal, so a
correction can never remove one.
"""

import re
from collections.abc import Iterable

from desdeo.api.evidence import EvidenceFact

DOMAIN_TERMS = frozenset(
    {
        "tradeoff",
        "tradeoffs",
        "trade",
        "multiplier",
        "multipliers",
        "lagrange",
        "objective",
        "objectives",
        "solution",
        "solutions",
        "compare",
        "comparison",
        "different",
        "difference",
        "differences",
        "preference",
        "preferences",
        "classification",
        "classified",
        "iteration",
        "iterations",
        "previous",
        "active",
        "ideal",
        "nadir",
        "explain",
        "explanation",
        "calculate",
        "aspiration",
        "aspirations",
        "improve",
        "improved",
        "improving",
        "improvement",
        "worse",
        "worst",
        "worsen",
        "worsened",
        "better",
        "best",
        "value",
        "values",
        "impair",
        "impaired",
        "sacrifice",
        "versus",
        "history",
        "reason",
        "because",
        "change",
        "changed",
        "increase",
        "decrease",
        "affect",
        "impact",
        "between",
        "which",
        "what",
        "rate",
        "rates",
        "level",
        "levels",
        "limit",
        "limits",
        "bound",
        "bounds",
        "pareto",
        "optimal",
        "maximize",
        "minimize",
        "maximized",
        "minimized",
        "direction",
        "current",
        "selected",
        "cost",
        # Action verbs and refusal words: a misspelled command must still be blocked ("Please finalzie").
        "finalize",
        "optimize",
        "solve",
        "save",
        "again",
        "recompute",
        "recalculate",
        "iterate",
        "weather",
        "stakeholder",
        "stakeholders",
        "evidence",
        # Real-world words that trigger the causality refusal ("mony" must still be refused).
        "money",
        "profit",
        "profits",
        "revenue",
        "revenues",
        "polluted",
        "pollution",
        "river",
        "water",
        "fishery",
        "factory",
        # Inflected forms stay as written instead of being "corrected" to the base form.
        "finalized",
        "finalizes",
        "optimized",
        "optimizes",
        "solved",
        "solver",
        "solvers",
        "solves",
        "saved",
        "saves",
        "recomputed",
        "recalculated",
        "iterated",
        "explains",
        "explained",
    }
)
# Common words near a domain term that must stay as written ("bitter" may become "better", "while" stays).
_KEEP = frozenset(
    {
        "while",
        "where",
        "whose",
        "white",
        "wrote",
        "write",
        "would",
        "could",
        "value",
        "trace",
        "trader",
        "traded",
        "space",
        "phase",
        "range",
        "price",
        "place",
        "above",
        "below",
        "about",
        "again",
        "other",
        "there",
        "these",
        "those",
        "their",
        "think",
        "thing",
        "words",
        "world",
        "worth",
        "level",
        "never",
        "after",
        "later",
        "rather",
        "better",
        "letter",
        "letters",
        "change",
        "charge",
        "chance",
        "impart",
        "same",
        "safe",
        "sale",
        "solid",
        "solved",
        "often",
        "agent",
        "weather",
        # Common words one or two edits from an action or refusal word (checked against /usr/share/dict/words).
        "sole",
        "soles",
        "sales",
        "sage",
        "sake",
        "sane",
        "shave",
        "shaved",
        "slave",
        "stave",
        "suave",
        "sawed",
        "silver",
        "solder",
        "factor",
        "factors",
        "fisher",
        "fishers",
        "finality",
        "finalist",
        "optimism",
        "optimist",
        "monkey",
        "revenge",
        "rider",
        "riders",
        "rover",
        "rivet",
        "riser",
        "riven",
        "waiter",
        "wager",
        "wafer",
        "waver",
        "watery",
        "waster",
        "integrate",
        "pollute",
        "polluter",
        "polluting",
        "shareholder",
        "shareholders",
        "iterable",
        "recompile",
        "recompose",
        "recompare",
        "recirculate",
        "explainer",
        "eminence",
        "weathered",
        # Words one edit from a unit name (checked against /usr/share/dict/words), with plurals
        "eros",
        "eurus",
        "kymogram",
        "kymograms",
        "liber",
        "libers",
        "lier",
        "liers",
        "lifer",
        "lifers",
        "lifter",
        "lifters",
        "liker",
        "likers",
        "limer",
        "limers",
        "liner",
        "liners",
        "linter",
        "linters",
        "lire",
        "lires",
        "lister",
        "listers",
        "literose",
        "literoses",
        "lithe",
        "lithes",
        "litra",
        "litras",
        "litter",
        "litters",
        "littress",
        "liver",
        "livers",
        "livre",
        "livres",
        "loiter",
        "loiters",
        "luter",
        "luters",
        "mater",
        "maters",
        "meeter",
        "meeters",
        "melter",
        "melters",
        "mere",
        "meres",
        "mester",
        "mesters",
        "metel",
        "metels",
        "meteor",
        "meteors",
        "mether",
        "methers",
        "metier",
        "metiers",
        "metra",
        "metras",
        "metretes",
        "metze",
        "metzes",
        "mewer",
        "mewers",
        "miter",
        "miters",
        "mitre",
        "mitres",
        "moter",
        "moters",
        "muter",
        "muters",
        "pfund",
        "pfunds",
        "poind",
        "poinds",
        "pond",
        "ponds",
        "tenne",
        "tennes",
        "tinne",
        "tinnes",
        "tone",
        "tones",
        "tonna",
        "tonnas",
        "tonner",
        "tonners",
    }
)
_WORD = re.compile(r"[A-Za-z]+")


# Units, so a misspelled unit ("eruos") reaches the unit refusal; the problem defines none.
UNITS = frozenset(
    {
        "euro",
        "euros",
        "dollar",
        "dollars",
        "pound",
        "pounds",
        "kilogram",
        "kilograms",
        "meter",
        "meters",
        "metre",
        "metres",
        "liter",
        "liters",
        "litre",
        "litres",
        "tonne",
        "tonnes",
        "currency",
        "currencies",
    }
)
_UNIT_SLOT = re.compile(r"(?:\d|\b(?:in|per|into))\s*$", re.IGNORECASE)


def _distance(a: str, b: str, limit: int) -> int:
    """Optimal string alignment distance (edits, with adjacent swaps), stopping early above ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2: list[int] = []
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i] + [0] * len(b)
        for j, char_b in enumerate(b, 1):
            cost = char_a != char_b
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and char_a == b[j - 2] and a[i - 2] == char_b:
                current[j] = min(current[j], previous2[j - 2] + 1)
        if min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    return previous[-1]


def _limit(word: str) -> int:
    return 2 if len(word) >= 8 else 1  # noqa: PLR2004 - longer words tolerate two slips


def objective_terms(facts: Iterable[EvidenceFact]) -> dict[str, str]:
    """Single-word objective names from the problem context, keyed by lower case (``rfish`` -> ``RFish``)."""
    terms: dict[str, str] = {}
    for fact in facts:
        if fact.kind == "problem_context" and isinstance(fact.value.get("objectives"), list):
            for objective in fact.value["objectives"]:
                name = objective.get("name") if isinstance(objective, dict) else None
                if isinstance(name, str) and _WORD.fullmatch(name) and len(name) >= 4:  # noqa: PLR2004
                    terms[name.casefold()] = name
    return terms


def correct_typos(message: str, facts: Iterable[EvidenceFact] = ()) -> tuple[str, list[tuple[str, str]]]:
    """Return the message with misspelled domain words replaced, and the (typo, correction) pairs made."""
    names = objective_terms(facts)
    vocabulary = {term: term for term in DOMAIN_TERMS | UNITS} | names
    corrections: list[tuple[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        word = match.group(0)
        folded = word.casefold()
        if len(folded) < 4 or folded in vocabulary or folded in _KEEP:  # noqa: PLR2004
            return word
        limit = _limit(folded)
        # Typos rarely hit the first letter; requiring it keeps "found" from becoming "bound", "that" "what".
        scored = sorted((_distance(folded, term, limit), term) for term in vocabulary if term[0] == folded[0])
        if not scored:
            return word
        best = [term for distance, term in scored if distance == scored[0][0] and distance <= limit]
        if len(best) > 1 and all(best[-1].startswith(term) for term in best):  # forms of one word: objective(s)
            best = [max(best, key=len)]
        if len(best) != 1:  # no candidate, or a tie the chat cannot decide
            return word
        # A unit only where one fits ("cost in eruos", "3 dollers"), so "a litle" does not become "a litre".
        if best[0] in UNITS and not _UNIT_SLOT.search(match.string[: match.start()]):
            return word
        corrections.append((word, vocabulary[best[0]]))
        return vocabulary[best[0]]

    return _WORD.sub(replace, message), corrections
