"""Phase 2: structural checks for "because" sentences (claim role ``attribution``).

A model may write a reason only in an attribution claim, and only if the sentence agrees with the reason
facts it cites. Every check here is deterministic; a sentence that fails one is not shown. The checks follow
``docs/research/why-questions-explanations.md`` section 4.3:

1. it cites a server-computed reason fact (checked by the caller);
2. every objective it names is covered by a cited fact;
3. the change it states for an objective (better, worse, higher, lower, unchanged) matches the evidence;
4. the classification it states for an objective matches the classification;
5. guarantee wording ("could not", "prevented", "held at") needs a hard NIMBUS bound;
6. a change the classification did not allow is never attributed to the classification;
7. no objective is said to change because of another objective;
8. real-world causes and absolute words ("always", "for any change") stay banned;
plus: "cannot ... without" needs the Pareto fact, "exactly on the limit" needs a binding bound, "short of
your aspiration" needs an unreached target, and "your classification changed" needs a non-empty change.

``why_claim_error`` adds checks for every claim of a why-answer, whatever its role. They come from the
manual audit of the v5 prose run on CSC Roihu (job 3555721), where models put reasons in fact and
interpretation claims and used causal verbs other than "because"
(``docs/experiments/2026-11-29-xnimbus-chat-v5-prose-roihu-benchmark.md``).
"""

import re
from collections.abc import Iterable
from typing import Any

from desdeo.api.evidence import EvidenceFact
from desdeo.api.nl_normalize import human_objective_label

REAL_WORLD = re.compile(
    r"\b(?:money|profits?|revenues?|pollut\w*|rivers?|water|fish(?:ery|eries|ing)?|weather|rain|factor(?:y|ies)"
    r"|government|council|people|residents|environment\w*|nature|physic\w*|chemic\w*|real[\s-]world"
    r"|in\s+reality)\b",
    re.IGNORECASE,
)
_CONNECTIVE = re.compile(
    r"\b(?:because|since|that\s+is\s+why|which\s+is\s+why|so|thanks\s+to|forc\w*|had\s+to|ha(?:s|ve)\s+to"
    r"|requir\w*|necessar\w*|caus\w*|le(?:d|ads)\s+to|linked\s+to|result\w*\s+in|in\s+turn|therefore"
    r"|which\s+allowed|as\s+a\s+result)\b",
    re.IGNORECASE,
)
_BECAUSE = re.compile(r"\b(?:because|since)\b", re.IGNORECASE)
_REASON_SOURCE = re.compile(
    r"\b(?:you|your|classif\w*|allowed|asked|NIMBUS|STOM|ASF|GUESS|subproblem|method|scalari[sz]ation"
    r"|target|aspiration|limits?\s+you\s+set)\b",
    re.IGNORECASE,
)
_COUNTERFACTUAL = re.compile(
    r"\bwould\s+(?:have|need|require|be|get|worsen|improve|make|cause|lead|mean)\b|\bif\s+you\s+had\b"
    r"|\bhad\s+you\b|\bwould\s+\w+\s+(?:worse|better)\b",
    re.IGNORECASE,
)
_NOT_ACTIVE = re.compile(
    r"\bnot\s+(?:active|binding)\b|\binactive\b|\b(?:inside|within)\s+the\s+limit\b", re.IGNORECASE
)
_POSITION = re.compile(r"\b(?:near|close\s+to|at)\s+(?:its\s+|the\s+)?(?:ideal|nadir|worst|best)\b", re.IGNORECASE)
_PREVENT_GAIN = re.compile(
    r"\b(?:prevent\w*|stopp?\w*|kept|keeps|blocked)\b[^.;]*?\bfrom\s+(?:rising|improving|getting\s+better|increasing"
    r"|going\s+up|growing)\b|\b(?:could\s*not|cannot|can't|couldn't)\s+(?:improve|get\s+better|rise|increase)\b",
    re.IGNORECASE,
)
_NUMBER_ORDER = re.compile(
    r"(?P<a>-?\d+(?:\.\d+)?)[^.;\d]*?\b(?P<op>above|below|higher\s+than|lower\s+than|greater\s+than|less\s+than"
    r"|more\s+than|over|under)\b[^.;\d-]*?(?P<b>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_CLASS_CHANGED_FOR = re.compile(
    r"\bclassification\b[^.;]*?\bchanged\b|\bchanged\s+(?:your|the)\s+classification\b|\breclassif\w*", re.IGNORECASE
)
_ABSOLUTE = re.compile(r"\balways\b|\bfor\s+any\s+change\b|\bin\s+every\s+case\b|\bnecessarily\b", re.IGNORECASE)
_CLASS_PHRASE = re.compile(
    r"\b(?:asked|allowed|let|wanted|set|classified|told|requested)\b(?P<body>[^.;:]*?)\bto\s+(?:be\s+)?['\"\u2018]?"
    r"(?P<cls>improve\s+until|improved?|stay|keep|remain|get\s+worse|get\s+better|be\s+better|worsen|impair(?:ed)?"
    r"|change\s+freely|vary\s+freely)\b",
    re.IGNORECASE,
)
_NEGATED_CHANGE = re.compile(
    r"\b(?:not|cannot|can't|never|no\s+longer|prevents?\s+\w+\s+from|preventing\s+\w+\s+from)\b[^.;,]*?"
    r"\b(?:worse|better|improv\w*|worsen\w*|getting\s+worse)\b",
    re.IGNORECASE,
)
_DIRECTION_WORDS = {
    "good": r"improv(?:ed|es|e|ing)|better|gained",
    "bad": r"worse|worsen(?:ed|s)?|deteriorat\w*|impaired|degraded|lost",
    "up": r"higher|increas(?:ed|es)|rose|grew|went\s+up",
    "down": r"lower|decreas(?:ed|es)|dropped|fell(?!\s+short)|declined|reduced|went\s+down",
    "same": r"stayed|unchanged|did\s+not\s+change|the\s+same",
}
_DIRECTION = re.compile(
    "|".join(f"(?P<{key}>\\b(?:{words})\\b)" for key, words in _DIRECTION_WORDS.items()), re.IGNORECASE
)
_GUARANTEE = re.compile(
    r"\b(?:could\s*not|cannot|can't|couldn't|was\s+not\s+allowed|were\s+not\s+allowed|not\s+allowed\s+to"
    r"|held\s+(?:at|to)|prevent\w*|forc\w*\s+to)\b|(?<!not\s)(?<!n't\s)\benforc(?:es|ed|ing)\b",
    re.IGNORECASE,
)
_PARETO_WORDING = re.compile(
    r"\b(?:cannot|can't|could\s*not|couldn't|can\s+only)\b[^.;]*\b(?:without|if)\b", re.IGNORECASE
)
_ON_LIMIT = re.compile(
    r"\b(?:right\s+on|on\s+the\s+limit|at\s+the\s+limit|limited\s+by|sits\s+on|limits?\s+(?:is|are)\s+reached)\b",
    re.IGNORECASE,
)
_SHORT_OF = re.compile(r"\bshort\s+of\b|\bdid\s+not\s+reach\b|\bdidn't\s+reach\b|\bnot\s+reached\b", re.IGNORECASE)
_CLASS_CHANGED = re.compile(r"\bclassification\s+changed\b|\bchanged\s+(?:your|the)\s+classification\b", re.IGNORECASE)
_ATTRIBUTES_TO_CLASSIFICATION = re.compile(
    r"\b(?:because|since)\b[^.;]*\b(?:you|your\s+classification|your\s+preference)\b"
    r"|\b(?:classification|preference)\s+(?:\w+\s+)?allow(?:ed|s)\b|\bwhich\s+allow(?:ed|s)\b"
    r"|\ballowed\s+by\s+(?:the|your)\s+classification\b",
    re.IGNORECASE,
)
_CLASS_WORDS: dict[str, set[str]] = {
    "improve until": {"improve_until"},
    "improve": {"improve", "improve_until"},
    "improved": {"improve", "improve_until"},
    "get better": {"improve", "improve_until"},
    "be better": {"improve", "improve_until"},
    "impaired": {"impair_until", "free"},
    "stay": {"keep"},
    "keep": {"keep"},
    "remain": {"keep"},
    "get worse": {"impair_until", "free"},
    "worsen": {"impair_until", "free"},
    "impair": {"impair_until", "free"},
    "change freely": {"free"},
    "vary freely": {"free"},
}


def _objectives(all_facts: Iterable[EvidenceFact]) -> dict[str, dict[str, Any]]:
    for fact in all_facts:
        if fact.kind == "problem_context" and isinstance(fact.value.get("objectives"), list):
            return {str(o["symbol"]): o for o in fact.value["objectives"] if isinstance(o, dict) and "symbol" in o}
    return {}


def _mentions(text: str, objectives: dict[str, dict[str, Any]]) -> list[tuple[int, int, str]]:
    """(start, end, symbol) of every objective named in the text, by problem name, human label, or symbol."""
    found = []
    for symbol, objective in objectives.items():
        patterns = [re.escape(symbol)]
        name = objective.get("name")
        if isinstance(name, str) and name:
            patterns.append(re.escape(name))
            human = human_objective_label(symbol, name)
            if human and human.casefold() not in {name.casefold(), symbol.casefold()}:
                patterns.append(re.escape(human))
        for match in re.finditer(rf"(?<![A-Za-z0-9_])(?:{'|'.join(patterns)})(?![A-Za-z0-9_])", text, re.IGNORECASE):
            found.append((match.start(), match.end(), symbol))
    return sorted(found)


def _subject_before(position: int, mentions: list[tuple[int, int, str]]) -> str | None:
    earlier = [symbol for start, _, symbol in mentions if start < position]
    return earlier[-1] if earlier else None


def _covered(cited: list[EvidenceFact]) -> set[str]:
    symbols: set[str] = set()
    for fact in cited:
        v = fact.value
        if fact.kind in {"classification", "preference_change"}:
            symbols.update(v.get("objectives") or v.get("classification") or {})
        if isinstance(v.get("symbol"), str):
            symbols.add(v["symbol"])
        for key in ("improve_set", "impair_set", "bound_violations"):
            symbols.update(v.get(key) or [])
        for key in ("row_symbol", "column_symbol"):
            if isinstance(v.get(key), str):
                symbols.add(v[key])
        symbols.update(v.get("objective_deltas_selected_minus_other") or {})
    return symbols


def _classes(cited: list[EvidenceFact], all_facts: Iterable[EvidenceFact] = ()) -> dict[str, set[str]]:
    """Classes per objective from the cited facts, plus this iteration's classification for the rest.

    The classification is one per iteration, so a claim cannot escape the check by citing another fact.
    """
    classes: dict[str, set[str]] = {}
    state = [fact for fact in all_facts if fact.kind == "classification"]
    for fact in [*cited, *state[:1]]:
        if fact.kind == "preference_attribution":
            classes.setdefault(fact.value["symbol"], set()).add(fact.value["classification"])
        elif fact.kind == "classification":
            for symbol, entry in fact.value["objectives"].items():
                if fact in cited or symbol not in classes:
                    classes.setdefault(symbol, set()).add(entry["class"])
        elif fact.kind == "binding_bound":
            classes.setdefault(fact.value["symbol"], set()).add(fact.value["classification"])
    return classes


def _changes(cited: list[EvidenceFact], objectives: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    """Allowed direction words per objective, from the observed change in the cited reason facts."""
    allowed: dict[str, set[str]] = {}
    for fact in cited:
        if fact.kind != "preference_attribution":
            continue
        symbol, change = fact.value["symbol"], fact.value["observed_change"]
        maximize = bool(objectives.get(symbol, {}).get("maximize", True))
        words = {
            "better": {"good", "up" if maximize else "down"},
            "worse": {"bad", "down" if maximize else "up"},
            "equal": {"same"},
        }[change]
        allowed.setdefault(symbol, set()).update(words)
    return allowed


def attribution_error(
    text: str, cited: list[EvidenceFact], all_facts: list[EvidenceFact], *, question: str = ""
) -> str | None:
    """Why an attribution sentence cannot be shown, or ``None`` when it agrees with its reason facts.

    ``question`` gives the objective a subjectless sentence ("This happened because ...") is about.
    """
    objectives = _objectives(all_facts)
    mentions = _mentions(text, objectives)
    if _ABSOLUTE.search(text):
        return "A reason must not use absolute words such as 'always'."
    asked = _asked_objective(question, objectives)
    if error := _connective_error(text, mentions, objectives, asked):
        return error
    if missing := sorted({symbol for _, _, symbol in mentions} - _covered(cited)):
        return f"The sentence names objectives that no cited fact covers: {missing}."
    return (
        _class_error(text, mentions, _classes(cited, all_facts))
        or _direction_error(text, mentions, _changes(cited, objectives))
        or _reason_direction_error(text, mentions, asked, _changes(cited, objectives))
        or _gate_error(text, cited)
    )


def why_claim_error(  # noqa: PLR0911 - one return per rule keeps each message next to its check
    text: str, role: str, cited: list[EvidenceFact], all_facts: list[EvidenceFact], *, question: str = ""
) -> str | None:
    """Checks for every claim of a why-answer, whatever its role; ``None`` when none applies."""
    objectives = _objectives(all_facts)
    mentions = _mentions(text, objectives)
    if any(fact.kind == "tradeoff" for fact in cited):
        return "Trade-off rates are local estimates at one solution, not reasons for a change; why-answers skip them."
    if role != "attribution" and _CONNECTIVE.search(text):
        return "Only attribution claims may give a reason or a consequence."
    if _COUNTERFACTUAL.search(text):
        return "A why-answer must not say what would have happened; that needs a new solution."
    if error := _class_error(text, mentions, _classes(cited, all_facts)):
        return error
    if _POSITION.search(text) and not any(fact.kind == "objective_value" for fact in cited):
        return "'Near its ideal' or 'near its nadir' needs a cited objective value."
    if error := _number_order_error(text):
        return error
    if _NOT_ACTIVE.search(text) and not any(
        fact.kind == "binding_bound" and not fact.value.get("binding") and not fact.value.get("violated")
        for fact in cited
    ):
        return "'Not active' needs a limit the server found inside, not on or past, its bound."
    if _PREVENT_GAIN.search(text):
        return "A classification limit only stops an objective from getting worse, never from improving."
    return _class_change_error(text, mentions, cited)


def asked_objective(question: str, all_facts: Iterable[EvidenceFact]) -> str | None:
    """The first objective a why-question names, or ``None``."""
    return _asked_objective(question, _objectives(all_facts))


def reason_is_about(text: str, cited: list[EvidenceFact], all_facts: Iterable[EvidenceFact], symbol: str) -> bool:
    """Whether a reason sentence explains ``symbol``: a cited fact covers it, and it is named or the fact's own."""
    if symbol not in _covered(cited):
        return False
    named = {found for _, _, found in _mentions(text, _objectives(all_facts))}
    return symbol in named or any(fact.value.get("symbol") == symbol for fact in cited)


def named_objectives(text: str, all_facts: Iterable[EvidenceFact]) -> set[str]:
    """Symbols of the objectives a text names, by problem name or symbol."""
    return _mention_symbols(text, _objectives(all_facts))


def _asked_objective(question: str, objectives: dict[str, dict[str, Any]]) -> str | None:
    named = _mentions(question, objectives)
    return named[0][2] if named else None


def _connective_error(
    text: str, mentions: list[tuple[int, int, str]], objectives: dict[str, dict[str, Any]], asked: str | None
) -> str | None:
    """Rules 7 and 8: what follows a connective names neither another objective nor a real-world cause."""
    for connective in _CONNECTIVE.finditer(text):
        clause = re.split(r"[.;]", text[connective.end() :], maxsplit=1)[0]
        if REAL_WORLD.search(clause):
            return "A reason may only refer to the classification and the XNIMBUS method, not real-world causes."
        subject = _subject_before(connective.start(), mentions) or asked
        others = {symbol for symbol in _mention_symbols(clause, objectives) if symbol != subject}
        if subject is not None and others:
            return "A reason must not say that one objective changed because of another objective."
        if _BECAUSE.fullmatch(connective.group()) and not _REASON_SOURCE.search(clause):
            return "A reason must name your classification or the XNIMBUS method that produced the solution."
    return None


def _reason_direction_error(
    text: str, mentions: list[tuple[int, int, str]], asked: str | None, allowed: dict[str, set[str]]
) -> str | None:
    """A change is not explained by a class that does not allow it ("improved because ... keep")."""
    for connective in _BECAUSE.finditer(text):
        subject = _subject_before(connective.start(), mentions) or asked
        stated = {m.lastgroup for m in _DIRECTION.finditer(text[: connective.start()])} | allowed.get(subject, set())
        clause = re.split(r"[.;]", text[connective.end() :], maxsplit=1)[0].lower()
        says_keep = re.search(r"\b(?:keep|stay|remain)\b", clause)
        says_impair = re.search(r"\b(?:impair\w*|get\s+worse|worsen)\b", clause)
        says_improve = re.search(r"\bimprov\w*|\bget\s+better\b", clause)
        if ("good" in stated and (says_keep or says_impair) and not says_improve) or (
            "bad" in stated and (says_keep or says_improve) and not says_impair
        ):
            return f"The sentence explains a change of {subject} by a classification that does not allow it."
    return None


def _number_order_error(text: str) -> str | None:
    for match in _NUMBER_ORDER.finditer(text):
        a, b = float(match.group("a")), float(match.group("b"))
        higher = match.group("op").lower().split()[0] in {"above", "higher", "greater", "more", "over"}
        if (higher and not a > b) or (not higher and not a < b):
            return f"The sentence compares {match.group('a')} and {match.group('b')} the wrong way round."
    return None


def _class_change_error(text: str, mentions: list[tuple[int, int, str]], cited: list[EvidenceFact]) -> str | None:
    if not _CLASS_CHANGED_FOR.search(text):
        return None
    changed = {
        symbol
        for fact in cited
        if fact.kind == "preference_change"
        for symbol in {**(fact.value.get("class_changes") or {}), **(fact.value.get("level_changes") or {})}
    }
    named = {symbol for _, _, symbol in mentions}
    if not changed or (named and not named <= changed):
        return "'Your classification changed' needs a recorded change for the objectives it names."
    return None


def _mention_symbols(text: str, objectives: dict[str, dict[str, Any]]) -> set[str]:
    return {symbol for _, _, symbol in _mentions(text, objectives)}


def _class_error(text: str, mentions: list[tuple[int, int, str]], classes: dict[str, set[str]]) -> str | None:
    for match in _CLASS_PHRASE.finditer(text):
        body_names = [symbol for start, _, symbol in mentions if match.start("body") <= start < match.end("body")]
        target = body_names[-1] if body_names else _subject_before(match.start(), mentions)
        if target is None or target not in classes:
            continue
        word = re.sub(r"\s+", " ", match.group("cls").lower())
        if not _CLASS_WORDS[word] & classes[target]:
            return f"The sentence states a classification for {target} that differs from the one you gave."
    return None


def _direction_error(text: str, mentions: list[tuple[int, int, str]], allowed: dict[str, set[str]]) -> str | None:
    masked = _CLASS_PHRASE.sub(lambda m: " " * len(m.group()), text)
    masked = _NEGATED_CHANGE.sub(lambda m: " " * len(m.group()), masked)
    for match in _DIRECTION.finditer(masked):
        subject = _subject_before(match.start(), mentions)
        if subject is None or subject not in allowed:
            continue
        if match.lastgroup not in allowed[subject]:
            return f"The sentence states a change for {subject} that the evidence does not show."
    return None


def _gate_error(text: str, cited: list[EvidenceFact]) -> str | None:
    """Rules 5 and 6, and the wording that needs a specific Phase 3 fact."""
    hard = any(
        (fact.kind == "preference_attribution" and fact.value.get("guarantee") == "hard_bound")
        or (fact.kind == "scalarization_identity" and fact.value.get("uses_classification_constraints"))
        or (fact.kind == "binding_bound" and fact.value.get("binding"))
        for fact in cited
    )
    inconsistent = any(
        fact.kind == "preference_attribution" and not fact.value.get("consistent_with_classification", True)
        for fact in cited
    )

    def cites(kind: str, check) -> bool:
        return any(fact.kind == kind and check(fact.value) for fact in cited)

    gates = [
        (_GUARANTEE, not hard, "Guarantee wording needs a hard bound of the NIMBUS subproblem."),
        (
            _ATTRIBUTES_TO_CLASSIFICATION,
            inconsistent,
            "A change your classification did not allow cannot be attributed to your classification.",
        ),
        (
            _PARETO_WORDING,
            not cites("pareto_property", lambda v: True),
            "'Cannot improve without' needs the server's Pareto check.",
        ),
        (_ON_LIMIT, not cites("binding_bound", lambda v: v.get("binding")), "'On the limit' needs a binding limit."),
        (
            _SHORT_OF,
            not cites("binding_bound", lambda v: v.get("aspiration_reached") is False),
            "'Short of your aspiration' needs an unreached aspiration level.",
        ),
        (
            _CLASS_CHANGED,
            not cites("preference_change", lambda v: bool(v.get("class_changes") or v.get("level_changes"))),
            "'Your classification changed' needs a recorded classification change.",
        ),
    ]
    return next((message for pattern, failing, message in gates if failing and pattern.search(text)), None)
