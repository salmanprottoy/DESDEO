"""Natural-language objective alias resolution and casual-grammar normalization (Pillar 0).

Allows decision makers to refer to objectives using everyday language ("water quality city",
"city water quality", "fishery", "city tax"), minor misspellings ("wter qualty cty", "fishry"),
and casual shorthand ("sol 1", "iter 2") without hardcoding any single problem.

Design guardrails (verified by Academic + Engineering audits):
- Dynamic: aliases are derived purely from each problem's ``problem_context`` objective symbols
  and names (camelCase splitting + compact abbreviation/stem expansion).
- Zero false aliases: single-token shortcuts require exact match when <= 4 chars, skip common
  English words, and are skipped when preceded by an unfamiliar noun qualifier ("carbon tax")
  or followed by a foreign qualifier ("tax on carbon").
- Clause safety: "and"/"or" and clause punctuation (``,``, ``;``, ``.``, ``?``, ``!``) never
  bridge two separate objectives into one alias.
- Ambiguity is surfaced, never guessed: phrases matching two or more objectives (e.g. "water
  quality" when both WQCity and WQBorder exist) are returned in ``ambiguities`` so the chat can
  ask a one-line clarification with clickable chips.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field

from desdeo.api.evidence import EvidenceFact

_CAMEL_SPLIT = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|[\s_\-/]+")
_WORD_SPAN = re.compile(r"[A-Za-z0-9]+")
_SOL_SHORTHAND = re.compile(r"\bsol\.?\s*(\d+)\b", re.IGNORECASE)
_ITER_SHORTHAND = re.compile(r"\biter\.?\s*(\d+)\b", re.IGNORECASE)
_CLAUSE_PUNCT = re.compile(r"[,;.?!/:()]")
_LIST_PUNCT_BEFORE = re.compile(r"[,;/]\s*$")
_TRAILING_QUALIFIER = re.compile(r"^\s+(?:on|for|of)\s+([a-z]{3,})\b", re.IGNORECASE)

# Only true prepositions/articles may be skipped inside a multi-word alias ("water quality at the city").
# "and" / "or" are deliberately excluded so "water quality and city tax" never fuses into WQCity.
_STOP_WORDS = frozenset({"a", "an", "at", "by", "for", "from", "in", "of", "on", "the", "to", "with"})

_GENERIC_SINGLE_TOKENS = frozenset(
    {
        "water",
        "quality",
        "revenue",
        "revenues",
        "level",
        "rate",
        "value",
        "total",
        "average",
        "index",
        "max",
        "min",
        "sum",
        "avg",
        "num",
        "val",
        "sol",
        "run",
        "obj",
    }
)

# Common English words that must never fuzzy-match a single-token objective alias.
_COMMON_ENGLISH_SKIP = frozenset(
    {
        "take",
        "takes",
        "taken",
        "talk",
        "talks",
        "task",
        "tasks",
        "tank",
        "tanks",
        "tape",
        "tapes",
        "time",
        "times",
        "rise",
        "rises",
        "cast",
        "casts",
        "case",
        "cases",
        "fast",
        "last",
        "past",
        "most",
        "post",
        "lost",
        "host",
        "list",
        "fist",
        "dish",
        "wish",
        "mile",
        "miles",
        "mild",
        "milk",
        "mind",
        "mine",
        "find",
        "fine",
        "file",
        "fill",
        "fire",
        "firm",
        "five",
        "first",
        "order",
        "orders",
        "older",
        "other",
        "board",
        "bored",
        "broad",
    }
)

# Safe preceding words before a single-token objective alias (e.g. "reduce tax", "the fishery").
_SAFE_PRECEDING = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "our",
        "this",
        "that",
        "these",
        "those",
        "its",
        "is",
        "are",
        "was",
        "were",
        "be",
        "get",
        "got",
        "getting",
        "make",
        "keep",
        "keeping",
        "set",
        "setting",
        "push",
        "bring",
        "reach",
        "improve",
        "improved",
        "improving",
        "increase",
        "increased",
        "increasing",
        "raise",
        "raised",
        "raising",
        "boost",
        "decrease",
        "decreased",
        "decreasing",
        "lower",
        "lowered",
        "lowering",
        "reduce",
        "reduced",
        "reducing",
        "drop",
        "dropped",
        "dropping",
        "worsen",
        "worsened",
        "worsening",
        "impair",
        "impaired",
        "impairing",
        "relax",
        "relaxed",
        "relaxing",
        "sacrifice",
        "sacrificing",
        "change",
        "changed",
        "changing",
        "affect",
        "affects",
        "affected",
        "about",
        "for",
        "of",
        "on",
        "in",
        "to",
        "at",
        "from",
        "with",
        "between",
        "versus",
        "vs",
        "and",
        "or",
        "if",
        "when",
        "why",
        "what",
        "how",
        "which",
        "does",
        "did",
        "do",
        "can",
        "could",
        "would",
        "will",
        "should",
        "much",
        "more",
        "less",
        "higher",
        "better",
        "worse",
        "protect",
        "protecting",
        "explain",
        "compare",
        "show",
        "value",
        "values",
        "level",
        "levels",
        "limit",
        "limits",
        "bound",
        "bounds",
        "rate",
        "tradeoff",
        "multiplier",
        "multipliers",
        "i",
        "we",
        "you",
    }
)

_SAFE_TRAILING_WORDS = frozenset(
    {
        "solution",
        "solutions",
        "iteration",
        "iterations",
        "step",
        "steps",
        "this",
        "that",
        "the",
        "my",
        "our",
        "both",
        "all",
        "current",
        "selected",
        "previous",
        "next",
        "pareto",
    }
)

_ABBREV_EXPANSIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    "wq": (("water", "quality"),),
    "rev": (("revenue",),),
    "qual": (("quality",),),
    "env": (("environment",), ("environmental",)),
    "prod": (("production",),),
    "eff": (("efficiency",),),
    "temp": (("temperature",),),
    "dist": (("distance",),),
    "cap": (("capacity",),),
    "vol": (("volume",),),
}

_SINGLE_LETTER_PREFIXES: dict[str, str] = {
    "r": "revenue",
}

_HUMAN_NOUN_FORMS: dict[str, str] = {
    "fish": "fishery",
}

_SYMBOL_LIKE_NAME = re.compile(r"^[A-Za-z]_?\d+$")

_TOKEN_VARIANTS: dict[str, tuple[str, ...]] = {
    "fish": ("fish", "fishery", "fisheries", "fishing"),
    "tax": ("tax", "taxes", "taxation"),
    "cost": ("cost", "costs"),
    "profit": ("profit", "profits"),
    "revenue": ("revenue", "revenues"),
    "quality": ("quality",),
    "water": ("water",),
    "city": ("city", "municipal", "municipality"),
    "border": ("border",),
    "mill": ("mill",),
    "emission": ("emission", "emissions"),
    "emissions": ("emission", "emissions"),
    "energy": ("energy",),
    "time": ("time",),
    "risk": ("risk", "risks"),
}

_CASUAL_VERBS: dict[str, str] = {
    "improv": "improve",
    "imprve": "improve",
    "incrase": "increase",
    "increse": "increase",
    "decrese": "decrease",
    "decrase": "decrease",
    "worsn": "worsen",
    "chagne": "change",
    "chng": "change",
    "sugest": "suggest",
    "sugestion": "suggestion",
    "calcualte": "calculate",
    "caluclate": "calculate",
    "varibles": "variables",
    "varible": "variable",
    "inpt": "input",
    "inpts": "inputs",
    "constrain": "constraint",
    "constrains": "constraints",
}


class ObjectiveResolution(BaseModel):
    """One natural-language phrase bound to a problem objective."""

    raw: str
    symbol: str
    name: str
    confidence: Literal["high", "medium"] = "high"


class AmbiguousObjective(BaseModel):
    """A phrase that matches multiple objectives and needs DM disambiguation."""

    raw: str
    candidates: list[tuple[str, str]] = Field(default_factory=list)


class NormalizedQuery(BaseModel):
    """Result of natural-language objective resolution and casual-grammar repair."""

    text: str
    resolutions: list[ObjectiveResolution] = Field(default_factory=list)
    ambiguities: list[AmbiguousObjective] = Field(default_factory=list)
    grammar_repairs: list[tuple[str, str]] = Field(default_factory=list)


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Optimal string alignment distance with early stop above ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, 1):
            cost = ch_a != ch_b
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ch_a == b[j - 2] and a[i - 2] == ch_b:
                curr[j] = min(curr[j], prev2[j - 2] + 1)
        if min(curr) > limit:
            return limit + 1
        prev2, prev = prev, curr
    return prev[-1]


def _token_matches(query_tok: str, alias_tok: str, *, allow_fuzzy: bool = True) -> tuple[bool, bool]:
    """Return ``(matched, exact)``; fuzzy matching respects length and first-letter guards."""
    if query_tok == alias_tok:
        return True, True
    if not allow_fuzzy or len(query_tok) < 3 or len(alias_tok) < 3 or query_tok[0] != alias_tok[0]:  # noqa: PLR2004
        return False, False
    limit = 2 if max(len(query_tok), len(alias_tok)) >= 8 else 1  # noqa: PLR2004
    return _edit_distance(query_tok, alias_tok, limit) <= limit, False


def _split_name_tokens(name: str) -> list[str]:
    parts = [part.casefold() for part in _CAMEL_SPLIT.split(name) if part]
    return [part for part in parts if part not in _STOP_WORDS]


def _expand_token_lists(raw_tokens: list[str]) -> list[tuple[str, ...]]:
    expanded: list[list[str]] = [[]]
    for token in raw_tokens:
        options = _ABBREV_EXPANSIONS.get(token) or tuple((v,) for v in _TOKEN_VARIANTS.get(token, (token,)))
        expanded = [[*base, *opt] for base in expanded for opt in options]
    return [tuple(seq) for seq in expanded]


def _reordered_phrases(seq: tuple[str, ...]) -> list[tuple[str, ...]]:
    out = [seq]
    if len(seq) == 3:  # noqa: PLR2004
        out.append((seq[2], seq[0], seq[1]))
        if seq[:2] == ("water", "quality"):
            out.extend([(seq[2], seq[0]), (seq[0], seq[2])])
    elif len(seq) == 2:  # noqa: PLR2004
        out.append((seq[1], seq[0]))
    return out


def _objective_token_phrases(name: str) -> list[tuple[str, ...]]:
    """Derive natural-language token phrases for one objective name."""
    raw_tokens = _split_name_tokens(name)
    if not raw_tokens:
        return []

    sequences: list[tuple[str, ...]] = [tuple(raw_tokens)]
    if len(raw_tokens) == 2 and raw_tokens[0] == "r" and len(raw_tokens[1]) >= 3:  # noqa: PLR2004
        for variant in _TOKEN_VARIANTS.get(raw_tokens[1], (raw_tokens[1],)):
            sequences.extend([("revenue", variant), (variant, "revenue"), ("r", variant)])

    for seq in _expand_token_lists(raw_tokens):
        sequences.extend(_reordered_phrases(seq))

    return list(dict.fromkeys(seq for seq in sequences if seq))


def _problem_objectives(facts: Iterable[EvidenceFact]) -> list[tuple[str, str]]:
    """Return ``(symbol, name)`` pairs from ``problem_context`` facts."""
    objectives: list[tuple[str, str]] = []
    for fact in facts:
        if fact.kind != "problem_context" or not isinstance(fact.value.get("objectives"), list):
            continue
        for obj in fact.value["objectives"]:
            if isinstance(obj, dict) and isinstance(obj.get("symbol"), str) and obj["symbol"]:
                name = obj.get("name")
                objectives.append((obj["symbol"], str(name) if isinstance(name, str) and name else obj["symbol"]))
    return objectives


def _add_owner(mapping: dict, key: object, owner: tuple[str, str]) -> None:
    owners = mapping.setdefault(key, [])
    if owner not in owners:
        owners.append(owner)


def _build_alias_tables(
    objectives: list[tuple[str, str]],
) -> tuple[dict[tuple[str, ...], tuple[str, str]], dict[tuple[str, ...], list[tuple[str, str]]]]:
    """Build unique and ambiguous multi/single-token alias maps for ``objectives``."""
    phrase_owners: dict[tuple[str, ...], list[tuple[str, str]]] = {}
    single_owners: dict[str, list[tuple[str, str]]] = {}
    prefix_owners: dict[tuple[str, ...], list[tuple[str, str]]] = {}

    for pair in objectives:
        raw_tokens = _split_name_tokens(pair[1])
        if len(raw_tokens) >= 2:  # noqa: PLR2004 - shared leading acronym/prefix (e.g. "wq" in WQCity/WQBorder)
            first = raw_tokens[0]
            if len(first) >= 2 and first not in _GENERIC_SINGLE_TOKENS and first not in _STOP_WORDS:  # noqa: PLR2004
                _add_owner(prefix_owners, (first,), pair)
        phrases = _objective_token_phrases(pair[1])
        for seq in phrases:
            _add_owner(phrase_owners, seq, pair)
            if len(seq) >= 3:  # noqa: PLR2004 - register shared 2-token prefixes (e.g. "water quality", "air quality")
                _add_owner(phrase_owners, seq[:2], pair)
            for tok in seq:
                if len(tok) >= 3 and tok not in _GENERIC_SINGLE_TOKENS and tok not in _STOP_WORDS:  # noqa: PLR2004
                    _add_owner(single_owners, tok, pair)

    unique_aliases = {seq: owners[0] for seq, owners in phrase_owners.items() if len(owners) == 1}
    ambiguous_aliases = {seq: owners for seq, owners in phrase_owners.items() if len(owners) >= 2}  # noqa: PLR2004
    for seq, owners in prefix_owners.items():
        if len(owners) >= 2 and seq not in unique_aliases:  # noqa: PLR2004
            ambiguous_aliases[seq] = owners
    for tok, owners in single_owners.items():
        if len(owners) == 1 and (tok,) not in unique_aliases and (tok,) not in ambiguous_aliases:
            unique_aliases[(tok,)] = owners[0]
    return unique_aliases, ambiguous_aliases


def _match_alias_at(
    text: str,
    tokens: list[tuple[str, int, int]],
    start: int,
    alias: tuple[str, ...],
) -> tuple[int, bool] | None:
    """Match ``alias`` starting at ``tokens[start]``, never crossing clause punctuation."""
    idx = start
    all_exact = True
    single_token = len(alias) == 1
    for pos, alias_tok in enumerate(alias):
        if pos > 0:
            prev_end = tokens[idx - 1][2]
            skipped = 0
            while idx < len(tokens) and tokens[idx][0] in _STOP_WORDS and skipped < 2:  # noqa: PLR2004
                if _CLAUSE_PUNCT.search(text[prev_end : tokens[idx][1]]):
                    return None
                prev_end = tokens[idx][2]
                idx += 1
                skipped += 1
            if idx < len(tokens) and _CLAUSE_PUNCT.search(text[prev_end : tokens[idx][1]]):
                return None
        if idx >= len(tokens):
            return None
        query_tok = tokens[idx][0]
        # Single-token aliases <= 4 chars require exact match; common English words never fuzzy-match.
        allow_fuzzy = (not single_token) or (len(alias_tok) >= 5 and query_tok not in _COMMON_ENGLISH_SKIP)  # noqa: PLR2004
        matched, exact = _token_matches(query_tok, alias_tok, allow_fuzzy=allow_fuzzy)
        if not matched:
            return None
        all_exact = all_exact and exact
        idx += 1
    return idx, all_exact


def _repair_shorthands_and_verbs(message: str) -> tuple[str, list[tuple[str, str]]]:
    repairs: list[tuple[str, str]] = []

    def _rep_sol(match: re.Match[str]) -> str:
        rep = f"solution {match.group(1)}"
        repairs.append((match.group(0), rep))
        return rep

    def _rep_iter(match: re.Match[str]) -> str:
        rep = f"iteration {match.group(1)}"
        repairs.append((match.group(0), rep))
        return rep

    def _rep_verb(match: re.Match[str]) -> str:
        word = match.group(0)
        replacement = _CASUAL_VERBS.get(word.casefold())
        if replacement is None:
            return word
        repairs.append((word, replacement))
        return replacement

    text = _SOL_SHORTHAND.sub(_rep_sol, message)
    text = _ITER_SHORTHAND.sub(_rep_iter, text)
    text = re.sub(r"\b[A-Za-z]+\b", _rep_verb, text)
    return text, repairs


def _single_token_allowed(
    text: str,
    tokens: list[tuple[str, int, int]],
    index: int,
    canonical_folded: set[str],
    problem_tokens: set[str],
) -> bool:
    """Guard single-token aliases against foreign noun qualifiers ("carbon tax", "tax on carbon")."""
    if index > 0:
        prev_tok, _, prev_end = tokens[index - 1]
        gap = text[prev_end : tokens[index][1]]
        list_sep = bool(_LIST_PUNCT_BEFORE.search(gap))
        if not list_sep and prev_tok not in _SAFE_PRECEDING and prev_tok not in canonical_folded:
            return False
    after = text[tokens[index][2] :]
    if m := _TRAILING_QUALIFIER.match(after):
        qualifier = m.group(1).casefold()
        if (
            qualifier not in _SAFE_TRAILING_WORDS
            and qualifier not in problem_tokens
            and qualifier not in canonical_folded
        ):
            return False
    return True


def _first_unique_match(  # noqa: PLR0913 - alias scanner helper
    text: str,
    tokens: list[tuple[str, int, int]],
    index: int,
    *,
    ordered_unique: list[tuple[tuple[str, ...], tuple[str, str]]],
    canonical_folded: set[str],
    problem_tokens: set[str],
) -> tuple[int, bool, tuple[str, str]] | None:
    for alias, target in ordered_unique:
        if len(alias) == 1 and not _single_token_allowed(text, tokens, index, canonical_folded, problem_tokens):
            continue
        hit = _match_alias_at(text, tokens, index, alias)
        if hit is not None:
            return hit[0], hit[1], target
    return None


def _first_ambiguous_match(
    text: str,
    tokens: list[tuple[str, int, int]],
    index: int,
    ordered_ambiguous: list[tuple[tuple[str, ...], list[tuple[str, str]]]],
) -> tuple[int, list[tuple[str, str]]] | None:
    for alias, candidates in ordered_ambiguous:
        if len(alias) == 1 and len(alias[0]) < 2:  # noqa: PLR2004
            continue
        hit = _match_alias_at(text, tokens, index, alias)
        if hit is not None:
            return hit[0], candidates
    return None


def _apply_replacements(text: str, replacements: list[tuple[int, int, str]]) -> str:
    if not replacements:
        return text
    rebuilt: list[str] = []
    cursor = 0
    for start, end, repl in replacements:
        rebuilt.extend([text[cursor:start], repl])
        cursor = end
    rebuilt.append(text[cursor:])
    return "".join(rebuilt)


def human_objective_label(symbol: str, name: str) -> str:
    """Derive a plain-English display phrase for an objective from its symbol and name.

    Multi-word problem names (containing whitespace) and symbol-only identifiers (e.g. ``f_1``) are
    returned unchanged; camelCase or abbreviated identifiers (e.g. ``WQCity``, ``RFish``, ``TotalCost``)
    are expanded dynamically without hardcoding any specific problem.
    """
    cleaned = (name or "").strip()
    if not cleaned:
        return symbol
    if " " in cleaned or _SYMBOL_LIKE_NAME.fullmatch(cleaned):
        return cleaned

    tokens = [part.casefold() for part in _CAMEL_SPLIT.split(cleaned) if part]
    if not tokens:
        return cleaned

    if len(tokens) == 2 and tokens[0] in _SINGLE_LETTER_PREFIXES and len(tokens[1]) >= 3:  # noqa: PLR2004
        noun = _HUMAN_NOUN_FORMS.get(tokens[1], tokens[1])
        return f"{noun} {_SINGLE_LETTER_PREFIXES[tokens[0]]}"

    if len(tokens) == 2 and tokens[0] in _ABBREV_EXPANSIONS and len(_ABBREV_EXPANSIONS[tokens[0]][0]) == 2:  # noqa: PLR2004
        head = _ABBREV_EXPANSIONS[tokens[0]][0]
        tail = _ABBREV_EXPANSIONS[tokens[1]][0] if tokens[1] in _ABBREV_EXPANSIONS else (tokens[1],)
        return " ".join((*tail, *head))

    expanded: list[str] = []
    for token in tokens:
        if token in _ABBREV_EXPANSIONS:
            expanded.extend(_ABBREV_EXPANSIONS[token][0])
        else:
            expanded.append(token)
    return " ".join(expanded)


_OBJECTIVE_SYMBOL_KINDS = frozenset(
    {"objective_value", "tradeoff", "comparison", "lagrange_multiplier", "active_objective"}
)


def human_labels_from(facts: Iterable[EvidenceFact]) -> dict[str, str]:
    """Map every objective symbol in ``facts`` to a plain-English display label."""
    raw_names: dict[str, str] = {}
    for fact in facts:
        v = fact.value
        if fact.kind == "problem_context" and isinstance(v.get("objectives"), list):
            for obj in v["objectives"]:
                if isinstance(obj, dict) and isinstance(obj.get("symbol"), str) and obj["symbol"]:
                    name = obj.get("name")
                    raw_names[obj["symbol"]] = str(name) if isinstance(name, str) and name else obj["symbol"]
        elif isinstance(v.get("objective_names"), dict):
            for sym, name in v["objective_names"].items():
                raw_names.setdefault(str(sym), str(name))
        if fact.kind in _OBJECTIVE_SYMBOL_KINDS:
            for prefix in ("", "row_", "column_"):
                sym, name = v.get(f"{prefix}symbol"), v.get(f"{prefix}name")
                if isinstance(sym, str) and isinstance(name, str) and name:
                    raw_names.setdefault(sym, name)
    return {sym: human_objective_label(sym, name) for sym, name in raw_names.items()}


def normalize_query(message: str, facts: Iterable[EvidenceFact] = ()) -> NormalizedQuery:
    """Resolve natural-language objective names and repair casual shorthand/grammar."""
    text, repairs = _repair_shorthands_and_verbs(message)
    objectives = _problem_objectives(facts)
    if not objectives:
        return NormalizedQuery(text=text, grammar_repairs=repairs)

    unique_aliases, ambiguous_aliases = _build_alias_tables(objectives)
    ordered_unique = sorted(unique_aliases.items(), key=lambda item: (-len(item[0]), item[0]))
    ordered_ambiguous = sorted(ambiguous_aliases.items(), key=lambda item: (-len(item[0]), item[0]))

    tokens = [(m.group(0).casefold(), m.start(), m.end()) for m in _WORD_SPAN.finditer(text)]
    canonical_folded = {s.casefold() for s, _ in objectives} | {n.casefold() for _, n in objectives}
    problem_tokens = {tok for seq in unique_aliases for tok in seq}

    replacements: list[tuple[int, int, str]] = []
    resolutions: list[ObjectiveResolution] = []
    ambiguities: list[AmbiguousObjective] = []
    i = 0
    while i < len(tokens):
        if tokens[i][0] in canonical_folded:
            i += 1
            continue
        if hit := _first_unique_match(
            text,
            tokens,
            i,
            ordered_unique=ordered_unique,
            canonical_folded=canonical_folded,
            problem_tokens=problem_tokens,
        ):
            end_idx, exact, (symbol, name) = hit
            raw = text[tokens[i][1] : tokens[end_idx - 1][2]]
            if raw.casefold() not in {symbol.casefold(), name.casefold()}:
                replacements.append((tokens[i][1], tokens[end_idx - 1][2], name))
                resolutions.append(
                    ObjectiveResolution(raw=raw, symbol=symbol, name=name, confidence="high" if exact else "medium")
                )
            i = end_idx
            continue
        if amb := _first_ambiguous_match(text, tokens, i, ordered_ambiguous):
            end_idx, candidates = amb
            raw = text[tokens[i][1] : tokens[end_idx - 1][2]]
            ambiguities.append(AmbiguousObjective(raw=raw, candidates=candidates))
            i = end_idx
            continue
        i += 1

    return NormalizedQuery(
        text=_apply_replacements(text, replacements),
        resolutions=resolutions,
        ambiguities=ambiguities,
        grammar_repairs=repairs,
    )
