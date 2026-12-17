"""Deterministic KKT-grounded step & draft-move advisor for XNIMBUS chat (Pillar 2).

Computes first-order local trade-off steps on the server so the decision maker (DM) does not
have to do mental arithmetic, while enforcing all Academic + Engineering verification invariants:

- Exact mixed max/min sign convention: ``delta_j = sigma_i * sigma_j * T_ij * delta_i``,
  displayed transparently in ``calculation_steps`` with explicit direction-flip factor.
- Clause-bounded rightmost-verb parsing so two-clause queries ("How much does RFish worsen if I
  improve WQCity by 0.01?") never flip signs; supports inverse budget phrasings ("give up 0.5 of
  RFish", "allow RFish to worsen by 0.5") and explicitly abstains on percentages ("%").
- Joint locality check over both objectives: ``rho_max = max(|delta_i|/R_i, |delta_j|/R_j)``
  (Tier 0 <= 1e-4 no change; Tier 1 <= 5% local; Tier 2 <= 20% rough local; Tier 3 > 20% capped).
- All four ideal/nadir bound checks, valid NIMBUS classification ("Change freely" at nadir,
  partner-at-bound abstention when zero headroom), and adaptive ``pair()`` rounding so small
  steps never render identically.
- Explicit ``|A| >= 3`` ceteris paribus disclosure, mutually exclusive single-partner options,
  and counter-anchoring follow-up chips.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.fact_text import num, pair, signed
from desdeo.api.nl_normalize import normalize_query

NimbusClassLabel = Literal["Improve freely", "Improve until", "Keep constant at", "Impair until", "Change freely"]
LocalityTier = Literal["local", "rough_local", "capped_exploratory"]

_NO_CHANGE_REL_TOL = 1e-4
_LOCAL_RHO_LIMIT = 0.05
_ROUGH_RHO_LIMIT = 0.20
_HEADROOM_WARN_LIMIT = 0.50
_BOUND_REL_EPS = 1e-6

_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_IMPROVE_VERBS = r"(?:improv(?:e|ed|ing)|make\s+\S+\s+better|better)"
_WORSEN_VERBS = r"(?:worsen(?:ed|ing)?|impair(?:ed|ing)?|relax(?:ed|ing)?|sacrific(?:e|ed|ing)|give\s+up)"
_INCREASE_VERBS = r"(?:increas(?:e|ed|ing)|rais(?:e|ed|ing)|boost(?:ed|ing)?|push(?:ed|ing)?|go(?:es|ing)?\s+up)"
_DECREASE_VERBS = r"(?:decreas(?:e|ed|ing)|lower(?:ed|ing)?|reduc(?:e|ed|ing)|drop(?:ped|ping)?|go(?:es|ing)?\s+down)"
_TARGET_VERBS = r"(?:get|set|reach|bring|move|push|raise|lower|improve|worsen|increase|decrease|reduce|keep)"
_CLAUSE_BOUNDARY = re.compile(r"(?:[,;?!]|\b(?:if|when|while|whereas|and|but|then)\b)", re.IGNORECASE)
_PERCENT_STEP = re.compile(rf"\b{_NUMBER}\s*%", re.IGNORECASE)

_STEP_QUERY_HINT = re.compile(
    rf"(?:\b(?:{_IMPROVE_VERBS}|{_WORSEN_VERBS}|{_INCREASE_VERBS}|{_DECREASE_VERBS}|get|reach|bring|move|set|allow)\b"
    rf".*?\b(?:to|until|at|by)?\s*{_NUMBER})"
    rf"|(?:\binstead\s+of\s+{_NUMBER}\b)"
    rf"|(?:\b[A-Za-z_]\w*\s+[+-]\d+(?:\.\d+)?(?!\s*%))"
    rf"|(?:\bhow\s+(?:much|can\s+i|do\s+i)\b.*?\b(?:{_IMPROVE_VERBS}|{_WORSEN_VERBS}|{_INCREASE_VERBS}|{_DECREASE_VERBS}|get|reach|change)\b)",
    re.IGNORECASE,
)
_EXPLICIT_COACHING_HINT = re.compile(
    r"\b(?:how\s+(?:do|can|could|should|would)\s+i|"
    r"what\s+should\s+i\s+(?:change|adjust|set|enter|put|use|do)|"
    r"help\s+me\s+(?:keep|improve|get|raise|lower|reduce|increase|decrease|relax|worsen|impair)|"
    r"want\s+(?:to\s+)?(?:keep|improve|get|raise|lower|reduce|increase|decrease|make|relax|worsen|impair|sacrifice))\b",
    re.IGNORECASE,
)
_QUALITATIVE_GOAL_HINT = re.compile(
    rf"(?:{_EXPLICIT_COACHING_HINT.pattern})|"
    r"\b(?:what\s+if|what\s+(?:would|will)\s+happen|what\s+happens|suppose\s+i|"
    r"if\s+(?:i\s+)?(?:improve|worsen|relax|impair|sacrifice|increase|decrease|raise|lower|reduce|bump|nudge|ease\s+off)|"
    r"(?:improve|relax|worsen|impair|bump|nudge|raise|lower)\w*\s+\S+(?:\s+\S+)?\s+(?:slightly|a\s+little|a\s+bit|up|down))\b",
    re.IGNORECASE,
)
_UI_MECHANICS_HINT = re.compile(
    r"\b(?:save|bookmark|finish|finali[sz]e|normal\s+controls|click\s+iterate)\b",
    re.IGNORECASE,
)
_INSTEAD_OF_NUM = re.compile(rf"\b(?:instead\s+of|rather\s+than)\s+{_NUMBER}(?!\s*%)\b", re.IGNORECASE)
_KEEP_HINT = re.compile(
    r"\b(?:keep(?:ing)?|maintain(?:ing)?|preserv(?:e|ing)|protect(?:ing)?|hold(?:ing)?|stay(?:ing)?|"
    r"constant|same|steady|unchanged|fixed|without\s+hurting|don'?t\s+hurt|not\s+worsen)\b",
    re.IGNORECASE,
)
_KEEP_STRICT_HINT = re.compile(
    r"\b(?:constant|same|steady|unchanged|fixed|maintain(?:ing)?|preserv(?:e|ing)|protect(?:ing)?|"
    r"stay(?:ing)?|without\s+hurting|don'?t\s+hurt|not\s+worsen)\b",
    re.IGNORECASE,
)
_HIGH_DIR_HINT = re.compile(r"\b(?:high|higher|up|increase|raise|boost|bump|maximi[sz]e)\b", re.IGNORECASE)
_LOW_DIR_HINT = re.compile(r"\b(?:low|lower|down|decrease|reduce|minimi[sz]e)\b", re.IGNORECASE)
_GOOD_DIR_HINT = re.compile(rf"(?:{_IMPROVE_VERBS}|\bgood\b|\bbest\b|\bnudge\b)", re.IGNORECASE)
_WORSEN_QUAL_HINT = re.compile(rf"(?:{_WORSEN_VERBS}|\bease\s+off\b)", re.IGNORECASE)
_QUALITATIVE_STEP_FRACTION = 0.02
_DEFAULT_QUALITATIVE_STEP = 0.05
_MORE_STEP_FRACTION = 0.05
_MORE_DEFAULT_STEP = 0.10
_MORE_IMPROVE_HINT = re.compile(
    r"\b(?:(?:improv|worsen|relax|increas|decreas|rais|lower|reduc|push|boost)\w*"
    r"(?:\s+(?!but\b|and\b|while\b|keeping\b|keep\b|with\b|without\b)[^\s,;?!]+){0,3}\s+"
    r"(?:more|further|higher|lower|better|again)"
    r"|more\s+improvement|even\s+(?:better|higher|lower)|push\s+(?:it|this)\s+(?:higher|lower|further))\b",
    re.IGNORECASE,
)


class StepMoveClass(BaseModel):
    """One objective entry in a draft NIMBUS classification using exact XNIMBUS UI labels."""

    symbol: str
    name: str
    nimbus_class: NimbusClassLabel
    level: float | None = None


class PartnerProjection(BaseModel):
    """Estimated first-order local change on one active partner objective."""

    symbol: str
    name: str
    maximize: bool
    current: float
    delta: float
    estimated: float
    tradeoff_rate: float
    rho: float
    bound_warning: str | None = None
    clamped_level: float | None = None
    max_step_before_bound: float | None = None


class DraftMove(BaseModel):
    """Structured server-computed draft move rendered as the Pillar 3 Draft Move card."""

    target_symbol: str
    target_name: str
    target_maximize: bool
    current_value: float
    target_value: float
    delta: float
    requested_target: float | None = None
    locality_tier: LocalityTier
    rho_max: float
    projections: list[PartnerProjection] = Field(default_factory=list)
    mutually_exclusive_options: bool = False
    ceteris_paribus_objectives: list[str] = Field(default_factory=list)
    classification: list[StepMoveClass] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    calculation_steps: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    is_local_estimate: bool = True


class StepAdvisorResult(BaseModel):
    """Either a verified draft move, a no-change note, or a typed abstention."""

    handled: bool = True
    move: DraftMove | None = None
    summary_text: str
    detail_sentences: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    follow_up_questions: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _ParsedStepRequest:
    target_symbol: str
    partner_symbol: str | None
    mode: Literal["improve_by", "worsen_by", "increase_by", "decrease_by", "to_target"]
    amount: float
    verb_hint: Literal["improve", "worsen", "increase", "decrease", "neutral"] = "neutral"
    explicit_override: bool = False


@dataclass(frozen=True)
class _ObjInfo:
    symbol: str
    name: str
    maximize: bool
    ideal: float | None
    nadir: float | None
    current: float
    value_evidence_id: str

    @property
    def sigma(self) -> float:
        return 1.0 if self.maximize else -1.0

    @property
    def span(self) -> float | None:
        if self.ideal is None or self.nadir is None:
            return None
        diff = abs(self.ideal - self.nadir)
        return diff if diff > 0 else None


def is_step_request(message: str) -> bool:
    """Return True when ``message`` looks like a quantified change / target-value step question."""
    return bool(_STEP_QUERY_HINT.search(message))


def _load_objectives(
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> tuple[dict[str, _ObjInfo], str | None]:
    prob_fact = next((f for f in context.facts if f.kind == "problem_context"), None)
    prob_meta: dict[str, dict[str, Any]] = {}
    if prob_fact is not None and isinstance(prob_fact.value.get("objectives"), list):
        for obj in prob_fact.value["objectives"]:
            if isinstance(obj, dict) and isinstance(obj.get("symbol"), str):
                prob_meta[obj["symbol"]] = obj

    sol_idx = 0 if focus_solution_index is None else focus_solution_index
    objs: dict[str, _ObjInfo] = {}
    for fact in context.facts:
        if fact.kind != "objective_value" or fact.source.get("solution_index") != sol_idx:
            continue
        sym = fact.value.get("symbol")
        val = fact.value.get("value")
        if not isinstance(sym, str) or not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        meta = prob_meta.get(sym, {})
        ideal, nadir = meta.get("ideal"), meta.get("nadir")
        objs[sym] = _ObjInfo(
            symbol=sym,
            name=str(meta.get("name") or fact.value.get("name") or sym),
            maximize=bool(meta.get("maximize", True)),
            ideal=float(ideal) if isinstance(ideal, (int, float)) and not isinstance(ideal, bool) else None,
            nadir=float(nadir) if isinstance(nadir, (int, float)) and not isinstance(nadir, bool) else None,
            current=float(val),
            value_evidence_id=fact.evidence_id,
        )
    return objs, (prob_fact.evidence_id if prob_fact is not None else None)


def _find_mentioned(message: str, objs: dict[str, _ObjInfo]) -> list[tuple[str, int, int]]:
    """Return every non-overlapping objective mention across ``message``, sorted by position."""
    raw_hits: list[tuple[str, int, int]] = []
    seen_spans: set[tuple[str, int, int]] = set()
    folded = message.casefold()
    for sym, info in objs.items():
        found_for_sym = False
        for token in (info.name, sym):
            if not token:
                continue
            for match in re.finditer(rf"\b{re.escape(token)}\b", message, re.IGNORECASE):
                span = (sym, match.start(), match.end())
                if span not in seen_spans:
                    seen_spans.add(span)
                    raw_hits.append(span)
                    found_for_sym = True
        if not found_for_sym and info.name and info.name.casefold() in folded:
            idx = 0
            needle = info.name.casefold()
            while (pos := folded.find(needle, idx)) >= 0:
                span = (sym, pos, pos + len(info.name))
                if span not in seen_spans:
                    seen_spans.add(span)
                    raw_hits.append(span)
                idx = pos + len(info.name)
    raw_hits.sort(key=lambda item: (item[1], -(item[2] - item[1])))
    filtered: list[tuple[str, int, int]] = []
    last_end = -1
    for sym, start, end in raw_hits:
        if start >= last_end:
            filtered.append((sym, start, end))
            last_end = end
    return filtered


def _local_before_clause(message: str, start: int, prev_mention_end: int) -> str:
    """Slice text before ``start``, bounded by the previous objective mention and clause boundaries."""
    raw = message[max(prev_mention_end, start - 50) : start]
    boundaries = list(_CLAUSE_BOUNDARY.finditer(raw))
    if boundaries:
        raw = raw[boundaries[-1].end() :]
    return raw


def _classify_verb_rightmost(snippet: str) -> Literal["improve", "worsen", "increase", "decrease", "neutral"]:
    """Return the verb closest to the objective (rightmost match), avoiding cross-clause bleed."""
    patterns: tuple[tuple[Literal["improve", "worsen", "increase", "decrease"], str], ...] = (
        ("worsen", _WORSEN_VERBS),
        ("improve", _IMPROVE_VERBS),
        ("decrease", _DECREASE_VERBS),
        ("increase", _INCREASE_VERBS),
    )
    best_pos = -1
    best_label: Literal["improve", "worsen", "increase", "decrease", "neutral"] = "neutral"
    for label, pattern in patterns:
        for match in re.finditer(pattern, snippet, re.IGNORECASE):
            if match.end() > best_pos:
                best_pos = match.end()
                best_label = label
    return best_label


def _mode_for_verb(
    verb: Literal["improve", "worsen", "increase", "decrease", "neutral"],
) -> Literal["improve_by", "worsen_by", "increase_by", "decrease_by"] | None:
    mapping: dict[str, Literal["improve_by", "worsen_by", "increase_by", "decrease_by"]] = {
        "improve": "improve_by",
        "worsen": "worsen_by",
        "increase": "increase_by",
        "decrease": "decrease_by",
    }
    return mapping.get(verb)


def _parse_trailing_step(
    sym: str,
    partner: str | None,
    before: str,
    after: str,
) -> _ParsedStepRequest | None:
    """Parse ``<obj> ...`` trailing target/shorthand/casual step requests (<= 6 returns)."""
    # Pattern 1: "<verb> <obj> [aspiration level] to|until|at <num>" (forbids trailing "%")
    if m := re.match(
        rf"\s+(?:(?:aspiration(?:\s+level)?|level|target|value)\s+)?(?:up\s+|down\s+)?(?:to|until|at)\s+({_NUMBER})(?!\s*%)\b",
        after,
        re.IGNORECASE,
    ):
        return _ParsedStepRequest(sym, partner, "to_target", float(m.group(1)), _classify_verb_rightmost(before))

    # Pattern 2: "<verb> <obj> [up|down] [to <verb>] by <num>" (supports "push WQCity up by 0.50")
    if m := re.match(
        rf"\s+(?:(?:up|down)\s+)?(?:(?:to\s+)?(?:{_IMPROVE_VERBS}|{_WORSEN_VERBS}|{_INCREASE_VERBS}|{_DECREASE_VERBS})\s+)?"
        rf"by\s+({_NUMBER})(?!\s*%)\b",
        after,
        re.IGNORECASE,
    ):
        after_verb = _classify_verb_rightmost(after[: m.start(1)])
        verb = after_verb if after_verb != "neutral" else _classify_verb_rightmost(before)
        if mode := _mode_for_verb(verb):
            return _ParsedStepRequest(sym, partner, mode, float(m.group(1)), verb)

    # Pattern 3: casual grammar without "by" or "to": "if increase WQCity 0.05" / "get RFish 4.5"
    if m := re.match(rf"\s+({_NUMBER})(?!\s*%)\b", after):
        verb = _classify_verb_rightmost(before)
        if mode := _mode_for_verb(verb):
            return _ParsedStepRequest(sym, partner, mode, float(m.group(1)), verb)
        if re.search(rf"\b{_TARGET_VERBS}\b", before, re.IGNORECASE):
            return _ParsedStepRequest(sym, partner, "to_target", float(m.group(1)), "neutral")

    # Pattern 4: signed shorthand right after objective: "WQCity +0.01?" or "RFish -0.2?"
    if m := re.match(r"\s*([+-])(\d+(?:\.\d+)?)(?!\s*%)\b", after):
        sign_verb: Literal["increase", "decrease"] = "increase" if m.group(1) == "+" else "decrease"
        mode_signed: Literal["increase_by", "decrease_by"] = "increase_by" if m.group(1) == "+" else "decrease_by"
        return _ParsedStepRequest(sym, partner, mode_signed, float(m.group(2)), sign_verb)
    return None


def _parse_mention_request(
    message: str,
    mentions: list[tuple[str, int, int]],
    idx: int,
) -> _ParsedStepRequest | None:
    """Try to extract a step request anchored on ``mentions[idx]``."""
    sym, start, end = mentions[idx]
    prev_end = mentions[idx - 1][2] if idx > 0 else 0
    before = _local_before_clause(message, start, prev_end)
    next_start = mentions[idx + 1][1] if idx + 1 < len(mentions) else len(message)
    after = message[end : min(next_start, end + 50)]
    others = list(dict.fromkeys(s for j, (s, _, _) in enumerate(mentions) if j != idx and s != sym))
    partner = others[0] if len(others) == 1 else None

    # Pattern 0 (prefix amount): "give up 0.5 of RFish", "improve 0.05 in WQCity"
    if m := re.search(rf"({_NUMBER})(?!\s*%)\s*(?:units?\s+)?(?:of|in|on|from)?\s*$", before, re.IGNORECASE):
        verb = _classify_verb_rightmost(before[: m.start()])
        if mode := _mode_for_verb(verb):
            return _ParsedStepRequest(sym, partner, mode, float(m.group(1)), verb)

    return _parse_trailing_step(sym, partner, before, after)


def _parse_step_request(
    message: str,
    objs: dict[str, _ObjInfo],
    *,
    explicit_override: bool = False,
) -> _ParsedStepRequest | None:
    """Extract ``(target_symbol, optional partner_symbol, mode, numeric amount)`` from ``message``."""
    mentions = _find_mentioned(message, objs)
    for idx in range(len(mentions)):
        if parsed := _parse_mention_request(message, mentions, idx):
            if explicit_override:
                return _ParsedStepRequest(
                    parsed.target_symbol,
                    parsed.partner_symbol,
                    parsed.mode,
                    parsed.amount,
                    parsed.verb_hint,
                    explicit_override=True,
                )
            return parsed
    return None


def _strip_instead_of(message: str) -> tuple[str, bool]:
    """Remove ``instead of <old_number>`` phrases so replacement targets parse cleanly."""
    cleaned, count = _INSTEAD_OF_NUM.subn(" ", message)
    return cleaned, count > 0


def _parse_history_anchored_step(  # noqa: PLR0913 - keyword flag preserves call clarity
    cleaned: str,
    objs: dict[str, _ObjInfo],
    history: Sequence[Any],
    context: EvidenceContext,
    focus_solution_index: int | None = None,
    *,
    explicit_override: bool = False,
) -> _ParsedStepRequest | None:
    """Resolve an omitted target objective from ``history`` for phrases like 'improve until 3.2 for RFish'."""
    if not history:
        return None
    verb_pat = rf"{_IMPROVE_VERBS}|{_WORSEN_VERBS}|{_INCREASE_VERBS}|{_DECREASE_VERBS}|get|set|reach|bring|move|push"
    match_target = re.search(
        rf"\b(?P<verb>{verb_pat})\b(?:\s+(?:it|this|that|aspiration(?:\s+level)?|level|target|value))*"
        rf"\s+(?:up\s+|down\s+)?(?:to|until|at)\s+(?P<num>{_NUMBER})(?!\s*%)\b",
        cleaned,
        re.IGNORECASE,
    )
    match_delta = (
        None
        if match_target
        else re.search(
            rf"\b(?P<verb>{_IMPROVE_VERBS}|{_WORSEN_VERBS}|{_INCREASE_VERBS}|{_DECREASE_VERBS})\b"
            rf"(?:\s+(?:it|this|that))?\s+(?:up\s+|down\s+)?by\s+(?P<num>{_NUMBER})(?!\s*%)\b",
            cleaned,
            re.IGNORECASE,
        )
    )
    m = match_target or match_delta
    if m is None:
        return None

    target_sym, _ = resolve_objective_from_history(history, context, focus_solution_index)
    if target_sym is None or target_sym not in objs:
        return None
    verb = _classify_verb_rightmost(m.group("verb"))
    amount = float(m.group("num"))
    mentions = [sym for sym, _, _ in _find_mentioned(cleaned, objs) if sym != target_sym]
    partner = mentions[0] if len(mentions) == 1 else None
    if match_target is not None:
        return _ParsedStepRequest(
            target_sym,
            partner,
            "to_target",
            amount,
            verb,
            explicit_override=explicit_override,
        )
    if mode := _mode_for_verb(verb):
        return _ParsedStepRequest(
            target_sym,
            partner,
            mode,
            amount,
            verb,
            explicit_override=explicit_override,
        )
    return None


def _check_solver_and_tradeoffs(
    context: EvidenceContext,
    sol_idx: int,
) -> tuple[dict[tuple[str, str], EvidenceFact], list[str], list[str], str | None]:
    """Return ``(tradeoff_map, active_symbols, active_eids, abstention_code)`` for ``sol_idx``."""
    status_fact = next(
        (f for f in context.facts if f.kind == "solver_status" and f.source.get("solution_index") == sol_idx),
        None,
    )
    if status_fact is not None and status_fact.value.get("success") is False:
        return {}, [], [status_fact.evidence_id], "solver_not_optimal"

    avail_fact = next(
        (
            f
            for f in context.facts
            if f.kind == "explanation_availability" and f.source.get("solution_index") == sol_idx
        ),
        None,
    )
    if avail_fact is not None and not avail_fact.value.get("available"):
        reason = str(avail_fact.value.get("reason") or "missing_lagrange_multipliers")
        code_map = {
            "actual_solver_unknown": "unknown_actual_solver",
            "missing_lagrange_multipliers": "missing_lagrange_multipliers",
            "effective_multipliers_unavailable": "effective_multipliers_unavailable",
            "no_reliable_tradeoffs": "fewer_than_two_active_objectives",
        }
        return {}, [], [avail_fact.evidence_id], code_map.get(reason, reason)

    tradeoffs: dict[tuple[str, str], EvidenceFact] = {}
    active_set: list[str] = []
    active_eids: list[str] = []
    for fact in context.facts:
        if fact.source.get("solution_index") != sol_idx:
            continue
        if fact.kind == "active_objective" and isinstance(fact.value.get("symbol"), str):
            sym = fact.value["symbol"]
            if sym not in active_set:
                active_set.append(sym)
                active_eids.append(fact.evidence_id)
        elif fact.kind == "tradeoff":
            row, col = fact.value.get("row_symbol"), fact.value.get("column_symbol")
            if isinstance(row, str) and isinstance(col, str):
                tradeoffs[(row, col)] = fact
    if len(active_set) < 2 or not tradeoffs:  # noqa: PLR2004
        return tradeoffs, active_set, active_eids, "fewer_than_two_active_objectives"
    return tradeoffs, active_set, active_eids, None


def _abstain(
    reason: str,
    text: str,
    follow_ups: list[str],
    cited: list[str] | None = None,
) -> StepAdvisorResult:
    return StepAdvisorResult(
        handled=True,
        move=None,
        summary_text=text,
        abstention_reason=reason,
        follow_up_questions=follow_ups,
        cited_evidence_ids=list(dict.fromkeys(cited or [])),
    )


def _check_target_verb_contradiction(
    req: _ParsedStepRequest,
    target: _ObjInfo,
    delta_i: float,
) -> StepAdvisorResult | None:
    tol = _NO_CHANGE_REL_TOL * (target.span or 1.0)
    delta_imp = target.sigma * delta_i
    direction = "higher" if target.maximize else "lower"
    if req.verb_hint == "improve" and delta_imp < -tol:
        return _abstain(
            "contradictory_target_direction",
            f"{target.name} is currently {num(target.current)}, and {direction} values are better; "
            f"moving to {num(req.amount)} would worsen it rather than improve it.",
            [f"What are the ideal and nadir bounds for {target.name}?"],
            [target.value_evidence_id],
        )
    if req.verb_hint == "worsen" and delta_imp > tol:
        return _abstain(
            "contradictory_target_direction",
            f"{target.name} is currently {num(target.current)}, and {direction} values are better; "
            f"moving to {num(req.amount)} would improve it rather than worsen it.",
            [f"What are the ideal and nadir bounds for {target.name}?"],
            [target.value_evidence_id],
        )
    if req.verb_hint == "increase" and delta_i < -tol:
        return _abstain(
            "contradictory_target_direction",
            f"{target.name} is currently {num(target.current)}, so moving to {num(req.amount)} would decrease it "
            "rather than increase it.",
            [f"What are the ideal and nadir bounds for {target.name}?"],
            [target.value_evidence_id],
        )
    if req.verb_hint == "decrease" and delta_i > tol:
        return _abstain(
            "contradictory_target_direction",
            f"{target.name} is currently {num(target.current)}, so moving to {num(req.amount)} would increase it "
            "rather than decrease it.",
            [f"What are the ideal and nadir bounds for {target.name}?"],
            [target.value_evidence_id],
        )
    return None


def _compute_delta_and_warnings(
    req: _ParsedStepRequest,
    target: _ObjInfo,
) -> tuple[float | None, list[str], StepAdvisorResult | None]:
    """Compute signed ``delta_i`` in original coordinate space and validate direction/bounds."""
    warnings: list[str] = []
    if req.mode != "to_target" and req.amount < 0:
        return (
            None,
            warnings,
            _abstain(
                "ambiguous_signed_delta",
                f"Please give a positive step size when asking to {req.verb_hint} {target.name}, "
                "or give a target value.",
                [f"What are the ideal and nadir bounds for {target.name}?"],
                [target.value_evidence_id],
            ),
        )

    if req.mode == "improve_by":
        delta_i = target.sigma * req.amount
    elif req.mode == "worsen_by":
        delta_i = -target.sigma * req.amount
    elif req.mode == "increase_by":
        delta_i = req.amount
    elif req.mode == "decrease_by":
        delta_i = -req.amount
    else:
        delta_i = req.amount - target.current
        if contra := _check_target_verb_contradiction(req, target, delta_i):
            return None, warnings, contra

    if target.maximize and target.current < 0 and req.mode in {"increase_by", "decrease_by"}:
        verb_effect = "improves" if delta_i > 0 else "worsens"
        cur_s, tgt_s = pair(target.current, target.current + delta_i)
        warnings.append(
            f"{target.name} is negative and maximized (currently {cur_s}), so moving to "
            f"{tgt_s} arithmetically {verb_effect} it."
        )

    return delta_i, warnings, None


def _check_target_bounds(
    target: _ObjInfo,
    target_val: float,
    prob_eid: str | None,
) -> StepAdvisorResult | None:
    span = target.span or 1.0
    eps = _BOUND_REL_EPS * span
    cited = [target.value_evidence_id, *([prob_eid] if prob_eid else [])]
    if target.ideal is not None and target.sigma * (target_val - target.ideal) > eps:
        headroom = max(0.0, target.sigma * (target.ideal - target.current))
        bound_dir = "higher than" if target.maximize else "lower than"
        follow = (
            [f"What happens if I improve {target.name} by {num(min(headroom, 0.05 * span))}?"]
            if headroom > _NO_CHANGE_REL_TOL * span
            else [f"What are the ideal and nadir bounds for {target.name}?"]
        )
        return _abstain(
            "target_exceeds_ideal",
            f"Warning: {num(target_val)} is {bound_dir} {target.name}'s ideal value of {num(target.ideal)} "
            f"(current value {num(target.current)}, maximum improvement headroom {num(headroom)}). "
            f"To push {target.name} as far as possible, classify it as Improve freely in XNIMBUS and click Iterate.",
            follow,
            cited,
        )
    if target.nadir is not None and target.sigma * (target.nadir - target_val) > eps:
        headroom = max(0.0, target.sigma * (target.current - target.nadir))
        bound_dir = "lower than" if target.maximize else "higher than"
        return _abstain(
            "target_worse_than_nadir",
            f"Warning: {num(target_val)} is {bound_dir} {target.name}'s nadir value of {num(target.nadir)} "
            f"(current value {num(target.current)}, relaxation headroom {num(headroom)}). "
            f"You can classify {target.name} as Change freely in XNIMBUS and click Iterate.",
            [f"What are the ideal and nadir bounds for {target.name}?"],
            cited,
        )
    return None


def _project_partner(
    target: _ObjInfo,
    partner: _ObjInfo,
    tradeoff_fact: EvidenceFact,
    delta_i: float,
) -> tuple[PartnerProjection | None, str | None]:
    raw_rate = tradeoff_fact.value.get("value")
    if not isinstance(raw_rate, (int, float)) or isinstance(raw_rate, bool):
        return None, "invalid_tradeoff_sign_or_value"
    rate = float(raw_rate)
    if not math.isfinite(rate) or rate >= 0:
        return None, "invalid_tradeoff_sign_or_value"

    # Exact mixed max/min formula: delta_j = sigma_i * sigma_j * T_ij * delta_i.
    delta_j = target.sigma * partner.sigma * rate * delta_i
    est_j = partner.current + delta_j
    rho_j = abs(delta_j) / partner.span if partner.span else 0.0
    eps_j = _BOUND_REL_EPS * (partner.span or 1.0)

    # Reject a partner that already sits at its bound in the required direction (zero headroom -> invalid NIMBUS move).
    worsening_partner = partner.sigma * delta_j < 0
    if worsening_partner and partner.nadir is not None:
        headroom_worsen = max(0.0, partner.sigma * (partner.current - partner.nadir))
        if headroom_worsen <= eps_j:
            return None, "partner_at_nadir"
    if not worsening_partner and partner.ideal is not None:
        headroom_imp = max(0.0, partner.sigma * (partner.ideal - partner.current))
        if headroom_imp <= eps_j:
            return None, "partner_at_ideal"

    bound_warning: str | None = None
    clamped: float | None = None
    max_step: float | None = None
    if partner.nadir is not None and partner.sigma * (partner.nadir - est_j) > eps_j:
        headroom_worsen = max(0.0, partner.sigma * (partner.current - partner.nadir))
        max_step = headroom_worsen / abs(rate)
        clamped = partner.nadir
        nadir_dir = "lower than" if partner.maximize else "higher than"
        bound_warning = (
            f"Warning: estimated {partner.name} ({num(est_j)}) is {nadir_dir} its nadir ({num(partner.nadir)}) — "
            f"clamped to {num(partner.nadir)} (Change freely); linearly allows at most {num(max_step)} change in "
            f"{target.name} via {partner.name} alone."
        )
    elif partner.ideal is not None and partner.sigma * (est_j - partner.ideal) > eps_j:
        headroom_imp = max(0.0, partner.sigma * (partner.ideal - partner.current))
        max_step = headroom_imp / abs(rate)
        clamped = partner.ideal
        ideal_dir = "higher than" if partner.maximize else "lower than"
        bound_warning = (
            f"Warning: estimated {partner.name} ({num(est_j)}) is {ideal_dir} its ideal ({num(partner.ideal)}) — "
            f"clamped to the problem limit ({num(partner.ideal)}, Improve freely)."
        )

    return (
        PartnerProjection(
            symbol=partner.symbol,
            name=partner.name,
            maximize=partner.maximize,
            current=partner.current,
            delta=delta_j,
            estimated=est_j,
            tradeoff_rate=rate,
            rho=rho_j,
            bound_warning=bound_warning,
            clamped_level=clamped,
            max_step_before_bound=max_step,
        ),
        None,
    )


def _build_nimbus_classification(
    objs: dict[str, _ObjInfo],
    target: _ObjInfo,
    target_val: float,
    delta_i: float,
    primary_partner: PartnerProjection,
) -> list[StepMoveClass]:
    """Build a valid NIMBUS 5-class draft classification using exact XNIMBUS UI labels."""
    delta_imp = target.sigma * delta_i
    classes: list[StepMoveClass] = []
    partner_level = (
        primary_partner.clamped_level if primary_partner.clamped_level is not None else primary_partner.estimated
    )
    for sym, info in objs.items():
        tol = _NO_CHANGE_REL_TOL * (info.span or 1.0)
        if sym == target.symbol:
            if delta_imp > 0:
                at_ideal = info.ideal is not None and abs(target_val - info.ideal) <= tol
                classes.append(
                    StepMoveClass(
                        symbol=sym,
                        name=info.name,
                        nimbus_class="Improve freely" if at_ideal else "Improve until",
                        level=None if at_ideal else round(target_val, 4),
                    )
                )
            else:
                at_nadir = info.nadir is not None and abs(target_val - info.nadir) <= tol
                classes.append(
                    StepMoveClass(
                        symbol=sym,
                        name=info.name,
                        nimbus_class="Change freely" if at_nadir else "Impair until",
                        level=None if at_nadir else round(target_val, 4),
                    )
                )
        elif sym == primary_partner.symbol:
            if delta_imp > 0:
                at_nadir = info.nadir is not None and abs(partner_level - info.nadir) <= tol
                classes.append(
                    StepMoveClass(
                        symbol=sym,
                        name=info.name,
                        nimbus_class="Change freely" if at_nadir else "Impair until",
                        level=None if at_nadir else round(partner_level, 4),
                    )
                )
            else:
                at_ideal = info.ideal is not None and abs(partner_level - info.ideal) <= tol
                classes.append(
                    StepMoveClass(
                        symbol=sym,
                        name=info.name,
                        nimbus_class="Improve freely" if at_ideal else "Improve until",
                        level=None if at_ideal else round(partner_level, 4),
                    )
                )
        else:
            classes.append(
                StepMoveClass(
                    symbol=sym,
                    name=info.name,
                    nimbus_class="Keep constant at",
                    level=round(info.current, 4),
                )
            )
    return classes


def _compute_locality_tier(
    target: _ObjInfo,
    delta_i: float,
    projections: list[PartnerProjection],
    objs: dict[str, _ObjInfo],
) -> tuple[LocalityTier, float, str]:
    rho_i = abs(delta_i) / target.span if target.span else 0.0
    bottleneck_name = target.name
    rho_max = rho_i
    for proj in projections:
        if proj.rho > rho_max:
            rho_max = proj.rho
            bottleneck_name = proj.name

    eta_max = 0.0
    if target.ideal is not None and target.nadir is not None:
        h_i = (
            max(0.0, target.sigma * (target.ideal - target.current))
            if target.sigma * delta_i > 0
            else max(0.0, target.sigma * (target.current - target.nadir))
        )
        if h_i > 0:
            eta_max = max(eta_max, abs(delta_i) / h_i)
    for proj in projections:
        p_info = objs[proj.symbol]
        if p_info.ideal is not None and p_info.nadir is not None:
            h_j = (
                max(0.0, p_info.sigma * (p_info.ideal - p_info.current))
                if p_info.sigma * proj.delta > 0
                else max(0.0, p_info.sigma * (p_info.current - p_info.nadir))
            )
            if h_j > 0:
                eta_max = max(eta_max, abs(proj.delta) / h_j)

    missing_span = target.span is None or any(objs[p.symbol].span is None for p in projections)
    if rho_max > _ROUGH_RHO_LIMIT:
        return "capped_exploratory", rho_max, bottleneck_name
    if rho_max > _LOCAL_RHO_LIMIT or eta_max > _HEADROOM_WARN_LIMIT or missing_span:
        return "rough_local", rho_max, bottleneck_name
    return "local", rho_max, bottleneck_name


def _format_step_summary(  # noqa: PLR0913 - structured formatting helper
    *,
    sol_num: int,
    target: _ObjInfo,
    effective_delta: float,
    effective_target: float,
    requested_target: float | None,
    tier: LocalityTier,
    rho_max: float,
    projections: list[PartnerProjection],
    mutually_exclusive: bool,
    ceteris_paribus_names: list[str],
) -> tuple[str, list[str]]:
    first = projections[0]
    p_dir = "worsening" if first.delta * (1.0 if first.maximize else -1.0) < 0 else "improving"
    cur_t, eff_t = pair(target.current, effective_target)
    cur_p, est_p = pair(first.current, first.estimated)
    if tier == "capped_exploratory" and requested_target is not None:
        _, req_t = pair(target.current, requested_target)
        lead = (
            f"In solution {sol_num}, moving {target.name} from {cur_t} to {req_t} "
            f"spans {round(rho_max * 100)}% of the objective range, beyond first-order KKT validity; "
            f"a smaller exploratory step to {eff_t} ({signed(effective_delta)}) locally "
            f"corresponds to {first.name} {p_dir} from {cur_p} to about {est_p} ({signed(first.delta)})."
        )
    else:
        lead = (
            f"In solution {sol_num}, moving {target.name} from {cur_t} to {eff_t} "
            f"({signed(effective_delta)}) locally corresponds to {first.name} {p_dir} from "
            f"{cur_p} to about {est_p} ({signed(first.delta)})."
        )

    details: list[str] = []
    if mutually_exclusive and len(projections) > 1:
        alts = "; ".join(
            f"trading only against {p.name} gives about {pair(p.current, p.estimated)[1]} ({signed(p.delta)})"
            for p in projections[1:]
        )
        details.append(f"Alternative single-partner options (keeping other active objectives fixed): {alts}.")
    if ceteris_paribus_names:
        details.append(
            f"This pairwise estimate holds {' and '.join(ceteris_paribus_names)} fixed at their current values."
        )
    if tier == "rough_local":
        details.append(
            "This is a relatively large step for a local linear estimate, so the true solver values may differ."
        )
    for proj in projections:
        if proj.bound_warning:
            details.append(proj.bound_warning)
    return lead, details


def _select_partner_symbols(  # noqa: PLR0913 - partner selection helper
    *,
    req: _ParsedStepRequest,
    target: _ObjInfo,
    objs: dict[str, _ObjInfo],
    active: list[str],
    active_eids: list[str],
    tradeoffs: dict[tuple[str, str], EvidenceFact],
    sol_num: int,
) -> tuple[list[str], StepAdvisorResult | None]:
    active_names = ", ".join(objs[s].name for s in active if s in objs)
    cited = [target.value_evidence_id, *active_eids]
    if target.symbol not in active:
        return [], _abstain(
            "inactive_or_degenerate_objective",
            f"{target.name} is not active in solution {sol_num}'s local KKT trade-offs, so no reliable step "
            f"estimate can be computed for it. Active objectives with reliable estimates here: {active_names}.",
            [f"Which objectives are active in solution {sol_num}?"],
            cited,
        )
    if req.partner_symbol is not None:
        if req.partner_symbol not in active:
            p_name = objs[req.partner_symbol].name if req.partner_symbol in objs else req.partner_symbol
            return [], _abstain(
                "inactive_or_degenerate_objective",
                f"{p_name} is not active in solution {sol_num}'s local KKT trade-offs, so no reliable step "
                f"estimate exists for {p_name}. Active objectives here: {active_names}.",
                [f"Which objectives are active in solution {sol_num}?"],
                cited,
            )
        return [req.partner_symbol], None
    partners = [s for s in active if s != target.symbol and (target.symbol, s) in tradeoffs]
    if not partners:
        return [], _abstain(
            "inactive_or_degenerate_objective",
            f"No reliable active partner trade-off is available for {target.name} in solution {sol_num}.",
            [f"Which objectives are active in solution {sol_num}?"],
            cited,
        )
    return partners, None


def _compute_projections(  # noqa: PLR0913 - pairwise KKT projection helper
    *,
    target: _ObjInfo,
    partner_symbols: list[str],
    objs: dict[str, _ObjInfo],
    tradeoffs: dict[tuple[str, str], EvidenceFact],
    delta_i: float,
    prob_eid: str | None,
    sol_num: int,
) -> tuple[list[PartnerProjection], list[str], StepAdvisorResult | None]:
    projections: list[PartnerProjection] = []
    cited: list[str] = [target.value_evidence_id, *([prob_eid] if prob_eid else [])]
    bound_errors: list[tuple[str, str, str]] = []
    for p_sym in partner_symbols:
        tf = tradeoffs.get((target.symbol, p_sym))
        if tf is None or p_sym not in objs:
            continue
        proj, proj_err = _project_partner(target, objs[p_sym], tf, delta_i)
        if proj_err in {"partner_at_nadir", "partner_at_ideal"}:
            bound_errors.append((objs[p_sym].name, proj_err, objs[p_sym].value_evidence_id))
            continue
        if proj_err is not None or proj is None:
            return (
                [],
                cited,
                _abstain(
                    proj_err or "invalid_tradeoff_sign_or_value",
                    f"The trade-off rate between {target.name} and {objs[p_sym].name} is not valid "
                    "for a local step estimate.",
                    [f"What are the Lagrange multipliers in solution {sol_num}?"],
                    [tf.evidence_id],
                ),
            )
        projections.append(proj)
        cited.extend([tf.evidence_id, objs[p_sym].value_evidence_id])
    if not projections:
        if bound_errors:
            p_name, code, p_eid = bound_errors[0]
            limit_word = "nadir" if code == "partner_at_nadir" else "ideal"
            return (
                [],
                cited,
                _abstain(
                    code,
                    f"{p_name} is already at its {limit_word} bound in solution {sol_num}, so it has no remaining "
                    f"headroom to absorb this change in {target.name}.",
                    [f"Which objectives are active in solution {sol_num}?"],
                    [*cited, p_eid],
                ),
            )
        return (
            [],
            cited,
            _abstain(
                "inactive_or_degenerate_objective",
                f"No reliable trade-off pair was found for {target.name} in solution {sol_num}.",
                [f"Which objectives are active in solution {sol_num}?"],
                cited,
            ),
        )
    return projections, cited, None


def _override_step_summary(
    *,
    sol_num: int,
    target: _ObjInfo,
    delta_i: float,
    primary: PartnerProjection,
    ceteris_paribus_names: list[str],
) -> tuple[str, list[str]]:
    """Format an explicit requested-target summary when linearity/bounds cannot hold the step."""
    p_dir = "worsening" if primary.delta * (1.0 if primary.maximize else -1.0) < 0 else "improving"
    cur_t, req_t = pair(target.current, target.current + delta_i)
    cur_p, est_p = pair(primary.current, primary.estimated)
    p_cls = "Change freely" if primary.maximize == (primary.delta < 0) else "Improve freely"
    if primary.clamped_level is not None:
        cls_advice = (
            f"classify {target.name} as Improve until {req_t} and {primary.name} as {p_cls}"
            if target.sigma * delta_i > 0
            else f"classify {target.name} as Impair until {req_t} and {primary.name} as {p_cls}"
        )
    else:
        cls_advice = f"classify {target.name} as Improve until {req_t}"
    lead = (
        f"In solution {sol_num}, moving {target.name} from {cur_t} to {req_t} ({signed(delta_i)}) goes beyond "
        f"first-order KKT validity and linearly projects {primary.name} {p_dir} from {cur_p} to about {est_p}; "
        f"{cls_advice}, then click Iterate to compute the real solver solution."
    )
    details: list[str] = []
    if ceteris_paribus_names:
        details.append(
            f"This pairwise estimate holds {' and '.join(ceteris_paribus_names)} fixed at their current values."
        )
    return lead, details


def _finalize_draft_move(  # noqa: PLR0913 - assembles verified DraftMove response
    *,
    req: _ParsedStepRequest,
    target: _ObjInfo,
    objs: dict[str, _ObjInfo],
    active: list[str],
    tradeoffs: dict[tuple[str, str], EvidenceFact],
    projections: list[PartnerProjection],
    delta_i: float,
    requested_target: float,
    warnings: list[str],
    cited: list[str],
    sol_num: int,
) -> StepAdvisorResult:
    tier, rho_max, bottleneck = _compute_locality_tier(target, delta_i, projections, objs)
    orig_projections = list(projections)
    orig_bound_warnings = [p.bound_warning for p in orig_projections if p.bound_warning]
    effective_delta, effective_target = delta_i, requested_target
    use_override = req.explicit_override and tier == "capped_exploratory"
    if use_override:
        local_delta = delta_i * (_LOCAL_RHO_LIMIT / rho_max)
        local_target = target.current + local_delta
        _, req_t = pair(target.current, requested_target)
        _, loc_t = pair(target.current, local_target)
        warnings.append(
            f"Requested target {target.name} = {req_t} spans {round(rho_max * 100)}% of {bottleneck}'s range, "
            f"beyond first-order KKT validity; apply this move to test {req_t} directly on Iterate "
            f"(a strictly local 5% step would instead move {target.name} by {signed(local_delta)} to {loc_t})."
        )
        warnings.extend(w for w in orig_bound_warnings if w not in warnings)
    elif tier == "capped_exploratory":
        scale = _LOCAL_RHO_LIMIT / rho_max
        effective_delta = delta_i * scale
        effective_target = target.current + effective_delta
        warnings.append(
            f"Requested change spans {round(rho_max * 100)}% of {bottleneck}'s range (over 20%); "
            f"showing a smaller exploratory step ({signed(effective_delta)}) instead."
        )
        valid_symbols = [p.symbol for p in projections]
        projections = [
            proj
            for p_sym in valid_symbols
            if (proj := _project_partner(target, objs[p_sym], tradeoffs[(target.symbol, p_sym)], effective_delta)[0])
            is not None
        ]
        warnings.extend(w for w in orig_bound_warnings if w not in warnings)
    elif tier == "rough_local":
        warnings.append(
            f"Large step ({round(rho_max * 100)}% of {bottleneck}'s range): local trade-off rates often shift at "
            "this size; verify with Iterate."
        )

    warnings.extend(p.bound_warning for p in projections if p.bound_warning and p.bound_warning not in warnings)
    mutually_exclusive = req.partner_symbol is None and len(projections) > 1
    primary = projections[0]
    ceteris_syms = sorted(s for s in active if s not in {target.symbol, primary.symbol})
    ceteris_names = [objs[s].name for s in ceteris_syms if s in objs]
    classification = _build_nimbus_classification(objs, target, effective_target, effective_delta, primary)

    # Exact direction-aware formula display (includes (-1) * when max/min directions differ).
    sign_prefix = "(-1) * " if target.maximize != primary.maximize else ""
    flip_note = " [max/min direction flip]" if target.maximize != primary.maximize else ""
    cur_t, eff_t = pair(target.current, effective_target)
    cur_p, est_p = pair(primary.current, primary.estimated)
    calc_steps = [
        f"Local step rule: delta({primary.name}) ~ {sign_prefix}({num(primary.tradeoff_rate)}) * "
        f"({signed(effective_delta)}) = {signed(primary.delta)}{flip_note} (holding other active objectives fixed).",
        f"{target.name}: {cur_t} -> {eff_t}; {primary.name}: {cur_p} -> ~{est_p}.",
    ]
    if target.span:
        share_label = "requested max range share" if tier == "capped_exploratory" else "max range share"
        calc_steps.append(
            f"{target.name} range: nadir {num(target.nadir)} to ideal {num(target.ideal)} "
            f"({share_label} {round(min(rho_max, 1.0) * 100)}% on {bottleneck})."
        )

    if use_override:
        lead, details = _override_step_summary(
            sol_num=sol_num,
            target=target,
            delta_i=delta_i,
            primary=primary,
            ceteris_paribus_names=ceteris_names,
        )
        for bw in orig_bound_warnings:
            if bw not in details:
                details.append(bw)
    else:
        lead, details = _format_step_summary(
            sol_num=sol_num,
            target=target,
            effective_delta=effective_delta,
            effective_target=effective_target,
            requested_target=requested_target if tier == "capped_exploratory" else None,
            tier=tier,
            rho_max=rho_max,
            projections=projections,
            mutually_exclusive=mutually_exclusive,
            ceteris_paribus_names=ceteris_names,
        )

    # Counter-anchoring follow-up chips (Psychologist spec): half-step + alternative/harmed partner + inputs.
    half_verb = "improve" if target.sigma * effective_delta > 0 else "relax"
    half_mag = abs(effective_delta) / 2.0
    follow_ups: list[str] = []
    if half_mag > _NO_CHANGE_REL_TOL * (target.span or 1.0):
        follow_ups.append(f"What if I {half_verb} {target.name} by {num(half_mag)}?")
    if mutually_exclusive and len(projections) > 1:
        follow_ups.append(
            f"What if I {half_verb} {target.name} by {num(abs(effective_delta))} against {projections[1].name}?"
        )
    else:
        follow_ups.append(f"How close is {primary.name} to its nadir?")
    follow_ups.append(f"What inputs produced solution {sol_num}?")

    move = DraftMove(
        target_symbol=target.symbol,
        target_name=target.name,
        target_maximize=target.maximize,
        current_value=target.current,
        target_value=effective_target,
        delta=effective_delta,
        requested_target=requested_target if tier == "capped_exploratory" else None,
        locality_tier=tier,
        rho_max=rho_max,
        projections=projections,
        mutually_exclusive_options=mutually_exclusive,
        ceteris_paribus_objectives=ceteris_names,
        classification=classification,
        warnings=warnings,
        calculation_steps=calc_steps,
        cited_evidence_ids=list(dict.fromkeys(cited)),
    )
    return StepAdvisorResult(
        handled=True,
        move=move,
        summary_text=lead,
        detail_sentences=details,
        follow_up_questions=follow_ups[:3],
        cited_evidence_ids=move.cited_evidence_ids,
    )


def advise_step(  # noqa: PLR0911 - sequential guardrail early-returns keep abstentions explicit
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None = None,
    history: Sequence[Any] = (),
) -> StepAdvisorResult | None:
    """Evaluate a quantified step/target request using verified KKT trade-offs."""
    cleaned, had_override = _strip_instead_of(message)
    if not is_step_request(message) and not is_step_request(cleaned):
        return None
    objs, prob_eid = _load_objectives(context, focus_solution_index)
    if not objs:
        return None
    if _PERCENT_STEP.search(cleaned) and _find_mentioned(cleaned, objs):
        return _abstain(
            "percentage_delta_unsupported",
            "Please give the change in objective units (or a target value) rather than a percentage, "
            "because local trade-off rates are computed per unit of each objective.",
            ["What are the ideal and nadir bounds for the objectives?"],
            [prob_eid] if prob_eid else [],
        )
    req = _parse_step_request(cleaned, objs, explicit_override=had_override) or _parse_history_anchored_step(
        cleaned, objs, history, context, focus_solution_index, explicit_override=had_override
    )
    if req is None:
        return None

    sol_idx = 0 if focus_solution_index is None else focus_solution_index
    sol_num = sol_idx + 1
    target = objs[req.target_symbol]

    if req.partner_symbol == req.target_symbol:
        return _abstain(
            "same_objective",
            f"A trade-off step requires two different objectives, not {target.name} against itself.",
            [f"Which objectives are active in solution {sol_num}?"],
            [target.value_evidence_id],
        )

    delta_i, warnings, err = _compute_delta_and_warnings(req, target)
    if err is not None or delta_i is None:
        return err

    if abs(delta_i) <= _NO_CHANGE_REL_TOL * (target.span or 1.0):
        return StepAdvisorResult(
            handled=True,
            move=None,
            summary_text=(
                f"In solution {sol_num}, {target.name} is already at {num(target.current)}, so no change is needed."
            ),
            abstention_reason="no_change_needed",
            follow_up_questions=[f"What trade-offs are active in solution {sol_num}?"],
            cited_evidence_ids=[target.value_evidence_id],
        )

    requested_target = target.current + delta_i
    if bound_err := _check_target_bounds(target, requested_target, prob_eid):
        return bound_err

    tradeoffs, active, active_eids, solver_err = _check_solver_and_tradeoffs(context, sol_idx)
    if solver_err is not None:
        return _abstain(
            solver_err,
            f"Local step estimates are not available for solution {sol_num} ({solver_err.replace('_', ' ')}). "
            "Inspect objective values or inputs, or adjust the XNIMBUS classification and click Iterate.",
            [f"What inputs produced solution {sol_num}?", f"What are the objective values in solution {sol_num}?"],
            [target.value_evidence_id, *active_eids],
        )

    partner_symbols, partner_err = _select_partner_symbols(
        req=req,
        target=target,
        objs=objs,
        active=active,
        active_eids=active_eids,
        tradeoffs=tradeoffs,
        sol_num=sol_num,
    )
    if partner_err is not None:
        return partner_err

    projections, cited, proj_err = _compute_projections(
        target=target,
        partner_symbols=partner_symbols,
        objs=objs,
        tradeoffs=tradeoffs,
        delta_i=delta_i,
        prob_eid=prob_eid,
        sol_num=sol_num,
    )
    if proj_err is not None:
        return proj_err

    return _finalize_draft_move(
        req=req,
        target=target,
        objs=objs,
        active=active,
        tradeoffs=tradeoffs,
        projections=projections,
        delta_i=delta_i,
        requested_target=requested_target,
        warnings=warnings,
        cited=cited,
        sol_num=sol_num,
    )


def _is_negated_cost(obj: _ObjInfo) -> bool:
    """Return True for negative-scale cost objectives stored as negated maximization (e.g. CityTax in [-9.7, 0])."""
    return (
        obj.maximize and obj.ideal is not None and obj.ideal <= 0.0 and obj.nadir is not None and obj.nadir < obj.ideal
    )


def _clause_after(message: str, end: int, next_start: int) -> str:
    raw = message[end : min(next_start, end + 35)]
    if match := _CLAUSE_BOUNDARY.search(raw):
        return raw[: match.start()]
    return raw


def _classify_qualitative_goal(
    clause: str,
    obj: _ObjInfo,
) -> Literal["keep", "keep_good", "improve", "relax"] | None:
    """Classify one objective clause into keep/keep_good/improve/relax, respecting negated costs."""
    if _WORSEN_QUAL_HINT.search(clause):
        return "relax"
    if _KEEP_STRICT_HINT.search(clause):
        return "keep"
    neg_cost = _is_negated_cost(obj)
    has_low = bool(_LOW_DIR_HINT.search(clause))
    has_high = bool(_HIGH_DIR_HINT.search(clause))
    has_good = bool(_GOOD_DIR_HINT.search(clause))
    has_keep = bool(_KEEP_HINT.search(clause))

    direction: Literal["improve", "relax"] | None = None
    if has_low and not has_high:
        direction = "improve" if (not obj.maximize or neg_cost) else "relax"
    elif has_high and not has_low:
        direction = "improve" if (obj.maximize and not neg_cost) else "relax"
    elif has_good:
        direction = "improve"

    if has_keep:
        if direction == "improve" or (has_high and obj.maximize):
            return "keep_good"
        return "keep"
    return direction


def _negated_cost_note(objs: list[_ObjInfo]) -> str | None:
    negated = [o for o in objs if _is_negated_cost(o)]
    if not negated:
        return None
    parts = [
        f"{o.name} is stored on a negative scale ({num(o.ideal)} is best / smallest cost, {num(o.nadir)} is worst), "
        f"so keeping {o.name} low means keeping its value closer to {num(o.ideal)} "
        "rather than letting it drop further negative"
        for o in negated
    ]
    return "Note: " + "; ".join(parts) + "."


def _qualitative_delta_mag(target: _ObjInfo, *, improve: bool = True) -> float:
    raw_delta = _QUALITATIVE_STEP_FRACTION * target.span if target.span is not None else _DEFAULT_QUALITATIVE_STEP
    bound = target.ideal if improve else target.nadir
    if bound is not None:
        headroom = (
            max(0.0, target.sigma * (bound - target.current))
            if improve
            else max(0.0, target.sigma * (target.current - bound))
        )
        return min(raw_delta, headroom)
    return raw_delta


def _qualitative_active_move(  # noqa: PLR0913 - structured advisor assembly helper
    *,
    target: _ObjInfo,
    keep_syms: list[str],
    relax_syms: list[str],
    mentioned_objs: list[_ObjInfo],
    objs: dict[str, _ObjInfo],
    active: list[str],
    tradeoffs: dict[tuple[str, str], EvidenceFact],
    prob_eid: str | None,
    delta_mag: float,
    sol_num: int,
    improve: bool = True,
) -> StepAdvisorResult | None:
    partner_sym = next((s for s in relax_syms if (target.symbol, s) in tradeoffs), None)
    if partner_sym is None:
        partner_sym = next(
            (s for s in active if s != target.symbol and s not in keep_syms and (target.symbol, s) in tradeoffs),
            None,
        )
    req = _ParsedStepRequest(
        target_symbol=target.symbol,
        partner_symbol=partner_sym,
        mode="improve_by" if improve else "worsen_by",
        amount=delta_mag,
        verb_hint="improve" if improve else "worsen",
    )
    delta_i, warnings, err = _compute_delta_and_warnings(req, target)
    if err is not None or delta_i is None:
        return None
    requested_target = target.current + delta_i
    if _check_target_bounds(target, requested_target, prob_eid) is not None:
        return None
    partner_symbols, partner_err = _select_partner_symbols(
        req=req,
        target=target,
        objs=objs,
        active=active,
        active_eids=[],
        tradeoffs=tradeoffs,
        sol_num=sol_num,
    )
    if partner_err is not None:
        return None
    projections, cited, proj_err = _compute_projections(
        target=target,
        partner_symbols=partner_symbols,
        objs=objs,
        tradeoffs=tradeoffs,
        delta_i=delta_i,
        prob_eid=prob_eid,
        sol_num=sol_num,
    )
    if proj_err is not None:
        return None
    result = _finalize_draft_move(
        req=req,
        target=target,
        objs=objs,
        active=active,
        tradeoffs=tradeoffs,
        projections=projections,
        delta_i=delta_i,
        requested_target=requested_target,
        warnings=warnings,
        cited=cited,
        sol_num=sol_num,
    )
    if result.move is None:
        return None

    extra_details: list[str] = []
    if keep_syms:
        keep_parts = [f"{objs[k].name} at {num(objs[k].current)}" for k in keep_syms if k in objs]
        if keep_parts:
            extra_details.append(
                f"Hold {', '.join(keep_parts)} (Keep constant at) and let {projections[0].name} absorb the trade-off."
            )
    if scale_note := _negated_cost_note(mentioned_objs):
        extra_details.append(scale_note)

    all_cited = list(
        dict.fromkeys(
            [
                *result.cited_evidence_ids,
                *(objs[k].value_evidence_id for k in keep_syms if k in objs),
            ]
        )
    )
    move = result.move.model_copy(update={"cited_evidence_ids": all_cited})
    return result.model_copy(
        update={
            "move": move,
            "detail_sentences": [*extra_details, *result.detail_sentences],
            "cited_evidence_ids": all_cited,
        }
    )


def _build_non_kkt_classification(
    objs: dict[str, _ObjInfo],
    target: _ObjInfo,
    suggested_val: float,
    keep_syms: list[str],
    worsen_candidates: list[_ObjInfo],
) -> list[StepMoveClass]:
    """Build a valid NIMBUS classification even when KKT multipliers are unavailable."""
    tol = _NO_CHANGE_REL_TOL * (target.span or 1.0)
    target_at_ideal = target.ideal is not None and abs(suggested_val - target.ideal) <= tol
    first_worsen = next(
        (
            cand
            for cand in worsen_candidates
            if cand.nadir is None
            or max(0.0, cand.sigma * (cand.current - cand.nadir)) > _BOUND_REL_EPS * (cand.span or 1.0)
        ),
        worsen_candidates[0] if worsen_candidates else None,
    )
    classes: list[StepMoveClass] = []
    for sym, info in objs.items():
        if sym == target.symbol:
            classes.append(
                StepMoveClass(
                    symbol=sym,
                    name=info.name,
                    nimbus_class="Improve freely" if target_at_ideal else "Improve until",
                    level=None if target_at_ideal else round(suggested_val, 4),
                )
            )
        elif sym in keep_syms:
            classes.append(
                StepMoveClass(
                    symbol=sym,
                    name=info.name,
                    nimbus_class="Keep constant at",
                    level=round(info.current, 4),
                )
            )
        elif first_worsen is not None and sym == first_worsen.symbol:
            info_tol = _NO_CHANGE_REL_TOL * (info.span or 1.0)
            if info.nadir is not None:
                headroom_worsen = max(0.0, info.sigma * (info.current - info.nadir))
                relax_mag = min(0.05 * (info.span or 1.0), headroom_worsen)
                if headroom_worsen <= info_tol or abs(headroom_worsen - relax_mag) <= info_tol:
                    classes.append(StepMoveClass(symbol=sym, name=info.name, nimbus_class="Change freely", level=None))
                else:
                    worsen_level = info.current - info.sigma * relax_mag
                    classes.append(
                        StepMoveClass(
                            symbol=sym,
                            name=info.name,
                            nimbus_class="Impair until",
                            level=round(worsen_level, 4),
                        )
                    )
            else:
                classes.append(StepMoveClass(symbol=sym, name=info.name, nimbus_class="Change freely", level=None))
        else:
            classes.append(
                StepMoveClass(
                    symbol=sym,
                    name=info.name,
                    nimbus_class="Keep constant at",
                    level=round(info.current, 4),
                )
            )
    return classes


def _qualitative_fallback_guidance(  # noqa: PLR0913 - formats non-KKT qualitative guidance
    *,
    target: _ObjInfo,
    keep_syms: list[str],
    relax_syms: list[str],
    mentioned_objs: list[_ObjInfo],
    objs: dict[str, _ObjInfo],
    active: list[str],
    active_eids: list[str],
    prob_eid: str | None,
    delta_mag: float,
    sol_num: int,
    extra_warnings: list[str] | None = None,
) -> StepAdvisorResult:
    suggested_val = target.current + target.sigma * delta_mag
    cur_t, sug_t = pair(target.current, suggested_val)
    range_str = (
        f" (range {num(target.nadir)} to {num(target.ideal)})"
        if target.nadir is not None and target.ideal is not None
        else ""
    )
    clauses = [f"set {target.name} to Improve until {sug_t} (currently {cur_t}{range_str})"]
    for sym in keep_syms:
        if sym in objs:
            clauses.append(f"keep {objs[sym].name} constant at {num(objs[sym].current)} (Keep constant at)")

    worsen_candidates = [
        objs[s]
        for s in [*relax_syms, *(k for k in active if k not in relax_syms), *(k for k in objs if k not in active)]
        if s in objs and s != target.symbol and s not in keep_syms
    ]
    seen_worsen = list(dict.fromkeys(worsen_candidates))
    if seen_worsen:
        worsen_names = " or ".join(o.name for o in seen_worsen[:2])
        clauses.append(f"allow {worsen_names} to worsen (Impair until or Change freely)")

    summary = (
        f"In the left XNIMBUS panel (from solution {sol_num}), try setting "
        + ", ".join(clauses)
        + ", then click Iterate."
    )
    details: list[str] = []
    if active:
        active_names = ", ".join(objs[s].name for s in active if s in objs)
        details.append(
            f"{target.name} is not active in solution {sol_num}'s local KKT trade-offs "
            f"(active here: {active_names}), so the solver will compute the resulting objective values on Iterate."
        )
    else:
        details.append(
            f"Local KKT trade-off rates are unavailable for solution {sol_num}, "
            "so the solver will compute the trade-off when you click Iterate."
        )
    if scale_note := _negated_cost_note(mentioned_objs):
        details.append(scale_note)
    warnings = list(extra_warnings or [])
    details.extend(warnings)

    cited = list(
        dict.fromkeys(
            [
                *(o.value_evidence_id for o in mentioned_objs),
                *([prob_eid] if prob_eid else []),
                *active_eids,
            ]
        )
    )
    classification = _build_non_kkt_classification(objs, target, suggested_val, keep_syms, seen_worsen)
    draft_move = DraftMove(
        target_symbol=target.symbol,
        target_name=target.name,
        target_maximize=target.maximize,
        current_value=target.current,
        target_value=suggested_val,
        delta=target.sigma * delta_mag,
        locality_tier="local",
        rho_max=abs(target.sigma * delta_mag) / target.span if target.span else 0.0,
        projections=[],
        mutually_exclusive_options=False,
        ceteris_paribus_objectives=[],
        classification=classification,
        warnings=warnings,
        calculation_steps=[],
        cited_evidence_ids=cited,
        is_local_estimate=False,
    )
    return StepAdvisorResult(
        handled=True,
        move=draft_move,
        summary_text=summary,
        detail_sentences=details,
        abstention_reason="qualitative_guidance",
        follow_up_questions=[
            f"Improve {target.name} more",
            f"Which objectives are active in solution {sol_num}?",
            f"Explain solution {sol_num} in plain language",
        ],
        cited_evidence_ids=cited,
    )


def resolve_objective_from_history(
    history: Sequence[Any],
    context: EvidenceContext,
    focus_solution_index: int | None = None,
) -> tuple[str | None, float | None]:
    """Return ``(symbol, last_suggested_target)`` from prior turns, normalizing aliases first."""
    objs, _ = _load_objectives(context, focus_solution_index)
    if not objs or not history:
        return None, None
    for turn in reversed(history):
        raw = str(getattr(turn, "content", "") or "")
        if not raw.strip():
            continue
        role = getattr(turn, "role", "user")
        if role == "assistant":
            for sym, info in objs.items():
                name_pat = "|".join(re.escape(t) for t in (info.name, sym) if t)
                if match := re.search(
                    rf"\b(?:moving|set|classif(?:y|ied))\s+(?:{name_pat})\s+"
                    rf"(?:from\s+{_NUMBER}\s+to|to\s+(?:Improve|Impair)\s+until)\s+({_NUMBER})",
                    raw,
                    re.IGNORECASE,
                ):
                    return sym, float(match.group(1))
        normalized = normalize_query(raw, context.facts).text
        mentions = _find_mentioned(normalized, objs)
        if mentions:
            return mentions[0][0], None
    return None, None


def _compute_escalated_delta(
    target: _ObjInfo,
    prev_target: float | None,
    *,
    improve: bool,
) -> tuple[float, list[str]]:
    """Compute progressive step magnitude toward ideal/nadir plus explicit clamp warnings if exceeded."""
    span = target.span or 1.0
    step_inc = _MORE_STEP_FRACTION * span if target.span is not None else _MORE_DEFAULT_STEP
    headroom = (
        max(0.0, target.sigma * (target.ideal - target.current))
        if improve and target.ideal is not None
        else max(0.0, target.sigma * (target.current - target.nadir))
        if not improve and target.nadir is not None
        else None
    )
    if prev_target is not None:
        prev_signed = prev_target - target.current
        same_dir = (target.sigma * prev_signed > 0) if improve else (target.sigma * prev_signed < 0)
        if same_dir:
            prev_mag = abs(prev_signed)
            desired = max(prev_mag * 2.0, prev_mag + step_inc)
        else:
            desired = step_inc
    else:
        desired = step_inc

    warnings: list[str] = []
    if headroom is not None and desired > headroom + _BOUND_REL_EPS * span:
        bound_val = target.ideal if improve else target.nadir
        bound_word = "ideal" if improve else "nadir"
        bound_dir = (
            ("higher than" if target.maximize else "lower than")
            if improve
            else ("lower than" if target.maximize else "higher than")
        )
        warnings.append(
            f"Warning: pushing {target.name} further would go {bound_dir} its {bound_word} value of "
            f"{num(bound_val)} (remaining headroom {num(headroom)})."
        )
        return headroom, warnings
    return desired, warnings


def advise_more_improvement(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None = None,
    history: Sequence[Any] = (),
) -> StepAdvisorResult | None:
    """Handle multi-turn 'improve more' / 'push higher' requests with KKT trade-offs and bound warnings."""
    if not _MORE_IMPROVE_HINT.search(message) or re.search(rf"\b{_NUMBER}\b", message):
        return None
    objs, prob_eid = _load_objectives(context, focus_solution_index)
    if not objs:
        return None

    sol_idx = 0 if focus_solution_index is None else focus_solution_index
    sol_num = sol_idx + 1
    mentions = _find_mentioned(message, objs)
    prev_sym, prev_target = resolve_objective_from_history(history, context, focus_solution_index)

    target_sym = mentions[0][0] if mentions else prev_sym
    if target_sym is None or target_sym not in objs:
        sample_chips = [f"Improve {o.name} more" for o in list(objs.values())[:3]]
        return _abstain(
            "missing_target_objective",
            f"Which objective in solution {sol_num} would you like to improve further?",
            sample_chips,
            [prob_eid] if prob_eid else [],
        )
    if mentions and mentions[0][0] != prev_sym:
        prev_target = None

    target = objs[target_sym]
    neg_cost = _is_negated_cost(target)
    wants_worsen = bool(_WORSEN_QUAL_HINT.search(message)) or (
        bool(_LOW_DIR_HINT.search(message)) and target.maximize and not neg_cost
    )
    improve = not wants_worsen

    tol = _NO_CHANGE_REL_TOL * (target.span or 1.0)
    bound_val = target.ideal if improve else target.nadir
    bound_word = "ideal" if improve else "nadir"
    headroom = (
        max(0.0, target.sigma * (target.ideal - target.current))
        if improve and target.ideal is not None
        else max(0.0, target.sigma * (target.current - target.nadir))
        if not improve and target.nadir is not None
        else None
    )
    if headroom is not None and headroom <= tol and bound_val is not None:
        cited = list(dict.fromkeys([target.value_evidence_id, *([prob_eid] if prob_eid else [])]))
        action_word = "improved" if improve else "relaxed"
        return _abstain(
            "target_exceeds_ideal" if improve else "target_worse_than_nadir",
            f"Warning: {target.name} is already at its {bound_word} value ({num(bound_val)}) in solution "
            f"{sol_num}, so it cannot be {action_word} any further.",
            [
                f"Show impact analysis for solution {sol_num}",
                f"What are the ideal and nadir bounds for {target.name}?",
            ],
            cited,
        )

    delta_mag, bound_warnings = _compute_escalated_delta(target, prev_target, improve=improve)
    tradeoffs, active, active_eids, solver_err = _check_solver_and_tradeoffs(context, sol_idx)
    mode_str: Literal["improve_by", "worsen_by"] = "improve_by" if improve else "worsen_by"
    verb_str: Literal["improve", "worsen"] = "improve" if improve else "worsen"

    if solver_err is None and target_sym in active:
        req = _ParsedStepRequest(
            target_symbol=target.symbol,
            partner_symbol=None,
            mode=mode_str,
            amount=delta_mag,
            verb_hint=verb_str,
        )
        partner_symbols, partner_err = _select_partner_symbols(
            req=req,
            target=target,
            objs=objs,
            active=active,
            active_eids=active_eids,
            tradeoffs=tradeoffs,
            sol_num=sol_num,
        )
        if partner_err is None:
            delta_i = target.sigma * delta_mag if improve else -target.sigma * delta_mag
            projections, cited, proj_err = _compute_projections(
                target=target,
                partner_symbols=partner_symbols,
                objs=objs,
                tradeoffs=tradeoffs,
                delta_i=delta_i,
                prob_eid=prob_eid,
                sol_num=sol_num,
            )
            if proj_err is None:
                res = _finalize_draft_move(
                    req=req,
                    target=target,
                    objs=objs,
                    active=active,
                    tradeoffs=tradeoffs,
                    projections=projections,
                    delta_i=delta_i,
                    requested_target=target.current + delta_i,
                    warnings=list(bound_warnings),
                    cited=cited,
                    sol_num=sol_num,
                )
                extra_followups = [
                    f"Improve {target.name} more",
                    f"Show trade-off ranking for {target.name}",
                    *(f for f in res.follow_up_questions if f != f"Improve {target.name} more"),
                ]
                return res.model_copy(
                    update={
                        "detail_sentences": [*bound_warnings, *res.detail_sentences],
                        "follow_up_questions": extra_followups[:3],
                    }
                )

    return _qualitative_fallback_guidance(
        target=target,
        keep_syms=[],
        relax_syms=[],
        mentioned_objs=[target],
        objs=objs,
        active=active,
        active_eids=active_eids,
        prob_eid=prob_eid,
        delta_mag=delta_mag,
        sol_num=sol_num,
        extra_warnings=bound_warnings,
    )


def _extract_qualitative_goals(
    message: str,
    objs: dict[str, _ObjInfo],
    history: Sequence[Any],
    context: EvidenceContext,
    focus_solution_index: int | None,
) -> tuple[dict[str, Literal["keep", "keep_good", "improve", "relax"]], list[str]]:
    """Extract per-objective qualitative goals from clauses or history fallback."""
    goals: dict[str, Literal["keep", "keep_good", "improve", "relax"]] = {}
    mentioned_order: list[str] = []
    mentions = _find_mentioned(message, objs)
    for idx, (sym, start, end) in enumerate(mentions):
        prev_end = mentions[idx - 1][2] if idx > 0 else 0
        next_start = mentions[idx + 1][1] if idx + 1 < len(mentions) else len(message)
        clause = f"{_local_before_clause(message, start, prev_end)} {_clause_after(message, end, next_start)}"
        goal = _classify_qualitative_goal(clause, objs[sym])
        if sym not in goals and goal is not None:
            goals[sym] = goal
            mentioned_order.append(sym)
    if not goals and history:
        prev_sym, _ = resolve_objective_from_history(history, context, focus_solution_index)
        if prev_sym is not None and prev_sym in objs:
            goal = _classify_qualitative_goal(message, objs[prev_sym])
            if goal is not None:
                goals[prev_sym] = goal
                mentioned_order = [prev_sym]
    return goals, mentioned_order


def advise_qualitative_preference(  # noqa: PLR0911 - clear sequential guardrail early returns
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None = None,
    history: Sequence[Any] = (),
) -> StepAdvisorResult | None:
    """Suggest concrete preference bounds for qualitative goals and unquantified 'what if' questions."""
    if (
        _MORE_IMPROVE_HINT.search(message)
        or not _QUALITATIVE_GOAL_HINT.search(message)
        or _UI_MECHANICS_HINT.search(message)
    ):
        return None
    objs, prob_eid = _load_objectives(context, focus_solution_index)
    if not objs:
        return None
    goals, mentioned_order = _extract_qualitative_goals(message, objs, history, context, focus_solution_index)
    if not goals:
        return None
    is_explicit_coaching = bool(_EXPLICIT_COACHING_HINT.search(message))

    sol_idx = 0 if focus_solution_index is None else focus_solution_index
    sol_num = sol_idx + 1
    tradeoffs, active, active_eids, solver_err = _check_solver_and_tradeoffs(context, sol_idx)

    improve_syms = [s for s in mentioned_order if goals[s] == "improve"]
    keep_good_syms = [s for s in mentioned_order if goals[s] == "keep_good"]
    target_sym = (
        next((s for s in improve_syms if s in active), None)
        or (improve_syms[0] if improve_syms else None)
        or next((s for s in keep_good_syms if s in active), None)
        or (keep_good_syms[0] if keep_good_syms else mentioned_order[0])
    )
    target = objs[target_sym]
    wants_improve = goals[target_sym] != "relax"
    keep_syms = [s for s in mentioned_order if s != target_sym and goals[s] in {"keep", "keep_good"}]
    relax_syms = [s for s in mentioned_order if s != target_sym and goals[s] == "relax"]
    mentioned_objs = [objs[s] for s in mentioned_order if s in objs]

    # Pure "what if" probes on inactive objectives fall through to grounded trade-off explanations (v6/v7 parity).
    if not is_explicit_coaching and (solver_err is not None or target_sym not in active):
        return None

    delta_mag = _qualitative_delta_mag(target, improve=wants_improve)
    if delta_mag <= _NO_CHANGE_REL_TOL * (target.span or 1.0):
        cited = list(dict.fromkeys([target.value_evidence_id, *([prob_eid] if prob_eid else [])]))
        bound_word = "ideal" if wants_improve else "nadir"
        bound_val = target.ideal if wants_improve else target.nadir
        action_word = "improved" if wants_improve else "relaxed"
        return StepAdvisorResult(
            handled=True,
            move=None,
            summary_text=(
                f"{target.name} is already at its {bound_word} value ({num(bound_val)}) in solution {sol_num}, "
                f"so it cannot be {action_word} further."
            ),
            abstention_reason="qualitative_guidance",
            follow_up_questions=[f"Which objectives are active in solution {sol_num}?"],
            cited_evidence_ids=cited,
        )

    if (
        solver_err is None
        and target_sym in active
        and (
            move_res := _qualitative_active_move(
                target=target,
                keep_syms=keep_syms,
                relax_syms=relax_syms,
                mentioned_objs=mentioned_objs,
                objs=objs,
                active=active,
                tradeoffs=tradeoffs,
                prob_eid=prob_eid,
                delta_mag=delta_mag,
                sol_num=sol_num,
                improve=wants_improve,
            )
        )
    ):
        return move_res

    return _qualitative_fallback_guidance(
        target=target,
        keep_syms=keep_syms,
        relax_syms=relax_syms,
        mentioned_objs=mentioned_objs,
        objs=objs,
        active=active,
        active_eids=active_eids,
        prob_eid=prob_eid,
        delta_mag=delta_mag,
        sol_num=sol_num,
    )
