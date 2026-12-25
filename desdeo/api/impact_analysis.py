"""Deterministic Impact Analysis and Trade-off Ranking for XNIMBUS chat.

Reproduces and extends every insight from the static Explainable NIMBUS sidebar
(``advanced-sidebar.svelte`` and Larraga, Afsar, Miettinen 2026) directly from
computed ``EvidenceContext`` facts:

- **Impact overview**: ranks active objectives by multiplier impact magnitude
  (corresponding to ``-1 * effective_multiplier`` in the impact bar chart) and
  identifies inactive objectives that currently have little impact on local trade-offs.
- **Trade-off ranking**: for a chosen target objective, ranks active partner
  objectives from strongest to weakest (Rank 1 = strong, Rank 2 = moderate,
  Rank 3+ = slight, inactive = minor), flags when a one-unit rate exceeds a
  partner's ``|ideal - nadir|`` span, and identifies lower-ranked objectives that
  usually incur a smaller local impact if impaired instead.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.fact_text import num
from desdeo.api.presentation import DataTableBlock, DataTableColumn

ImpactKind = Literal["impact_overview", "tradeoff_ranking", "unavailable"]

_DEFINITIONAL_CONCEPT_CUE = re.compile(
    r"^\s*(?:what\s+(?:is|are|does)\s+(?:an?\s+)?(?:impact\s+analysis|trade-?off\s+ranking|minor\s+trade-?off)|"
    r"define\s+(?:impact\s+analysis|trade-?off\s+ranking))\b",
    re.IGNORECASE,
)
_TRADEOFF_RANKING_HINT = re.compile(
    r"\b(?:trade[\s-]?off\s+rank\w*|rank(?:ed|ing)?\s+(?:the\s+|of\s+)?trade[\s-]?offs?"
    r"|strong(?:est)?\s+trade[\s-]?off|moderate\s+trade[\s-]?off|slight\s+trade[\s-]?off"
    r"|minor\s+trade[\s-]?off|impair(?:ed)?\s+(?:the\s+)?(?:most|least)"
    r"|most\s+(?:impaired|affected)\s+if|least\s+(?:impaired|affected)\s+if"
    r"|lower[\s-]ranked\s+objective|smaller\s+(?:local\s+)?impact|impair\s+instead"
    r"|do\s+not\s+want\s+to\s+impair|don'?t\s+want\s+to\s+impair)\b",
    re.IGNORECASE,
)
_IMPACT_OVERVIEW_HINT = re.compile(
    r"\b(?:impact\s+analysis|which\s+objectives?\s+(?:currently\s+)?influenc\w*"
    r"|influential\s+objectives?|objectives?\s+(?:that|which)\s+influenc\w*"
    r"|(?:strongest|highest|biggest|largest|most|weakest|lowest|least|little)\s+(?:local\s+)?impact"
    r"|little\s+impact(?:\s+on\s+(?:the\s+)?trade[\s-]?offs?)?"
    r"|no\s+impact|what\s+drives\s+(?:this|the)\s+solution"
    r"|rank\s+(?:the\s+)?objectives?\s+by\s+impact|relative\s+participation|multiplier\s+impact)\b",
    re.IGNORECASE,
)


class ImpactAnalysisResult(BaseModel):
    """Structured deterministic answer for Impact Analysis or Trade-off Ranking queries."""

    kind: ImpactKind
    summary_text: str
    detail_sentences: list[str] = Field(default_factory=list)
    data_table: DataTableBlock | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    is_local_estimate: bool = True


@dataclass(frozen=True)
class _ObjMeta:
    symbol: str
    name: str
    ideal: float | None
    nadir: float | None
    maximize: bool

    @property
    def span(self) -> float | None:
        if self.ideal is None or self.nadir is None:
            return None
        diff = abs(self.ideal - self.nadir)
        return diff if diff > 0 else None


@dataclass(frozen=True)
class _SolutionImpactData:
    sol_idx: int
    sol_num: int
    objectives: dict[str, _ObjMeta]
    prob_eid: str | None
    avail_fact: EvidenceFact | None
    solver_status_fact: EvidenceFact | None
    multipliers: dict[str, tuple[float, str]]
    active_symbols: list[str]
    active_eids: dict[str, str]
    tradeoffs: dict[tuple[str, str], EvidenceFact]


def is_impact_analysis_query(message: str) -> bool:
    """Return True when ``message`` asks for Impact Analysis or Trade-off Ranking."""
    if _DEFINITIONAL_CONCEPT_CUE.search(message) and not re.search(
        r"\b(?:solution\s+\d+|f_?\d+)\b", message, re.IGNORECASE
    ):
        return False
    return bool(_TRADEOFF_RANKING_HINT.search(message) or _IMPACT_OVERVIEW_HINT.search(message))


def _extract_objectives(prob_fact: EvidenceFact | None) -> dict[str, _ObjMeta]:
    objectives: dict[str, _ObjMeta] = {}
    if prob_fact is None or not isinstance(prob_fact.value.get("objectives"), list):
        return objectives
    for raw in prob_fact.value["objectives"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("symbol"), str):
            continue
        ideal = raw.get("ideal")
        nadir = raw.get("nadir")
        objectives[raw["symbol"]] = _ObjMeta(
            symbol=raw["symbol"],
            name=str(raw.get("name") or raw["symbol"]),
            ideal=float(ideal) if isinstance(ideal, (int, float)) and not isinstance(ideal, bool) else None,
            nadir=float(nadir) if isinstance(nadir, (int, float)) and not isinstance(nadir, bool) else None,
            maximize=bool(raw.get("maximize", True)),
        )
    return objectives


def _load_solution_impact_data(context: EvidenceContext, sol_idx: int) -> _SolutionImpactData:
    prob_fact = next((f for f in context.facts if f.kind == "problem_context"), None)
    objectives = _extract_objectives(prob_fact)

    avail_fact: EvidenceFact | None = None
    solver_status_fact: EvidenceFact | None = None
    multipliers: dict[str, tuple[float, str]] = {}
    active_symbols: list[str] = []
    active_eids: dict[str, str] = {}
    tradeoffs: dict[tuple[str, str], EvidenceFact] = {}

    for fact in context.facts:
        if fact.source.get("solution_index") != sol_idx:
            continue
        if fact.kind == "explanation_availability":
            avail_fact = fact
        elif fact.kind == "solver_status":
            solver_status_fact = fact
        elif fact.kind == "lagrange_multiplier" and isinstance(fact.value.get("symbol"), str):
            val = fact.value.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                multipliers[fact.value["symbol"]] = (float(val), fact.evidence_id)
        elif fact.kind == "active_objective" and isinstance(fact.value.get("symbol"), str):
            sym = fact.value["symbol"]
            if sym not in active_eids:
                active_symbols.append(sym)
                active_eids[sym] = fact.evidence_id
        elif fact.kind == "tradeoff":
            row, col = fact.value.get("row_symbol"), fact.value.get("column_symbol")
            if isinstance(row, str) and isinstance(col, str):
                tradeoffs[(row, col)] = fact

    return _SolutionImpactData(
        sol_idx=sol_idx,
        sol_num=sol_idx + 1,
        objectives=objectives,
        prob_eid=prob_fact.evidence_id if prob_fact is not None else None,
        avail_fact=avail_fact,
        solver_status_fact=solver_status_fact,
        multipliers=multipliers,
        active_symbols=active_symbols,
        active_eids=active_eids,
        tradeoffs=tradeoffs,
    )


def _find_mentioned_symbols(text: str, objectives: dict[str, _ObjMeta]) -> list[str]:
    hits: list[tuple[int, int, str]] = []
    folded = text.casefold()
    for sym, meta in objectives.items():
        matched = False
        for token in (meta.name, sym):
            if not token:
                continue
            for m in re.finditer(rf"\b{re.escape(token)}\b", text, re.IGNORECASE):
                hits.append((m.start(), m.end(), sym))
                matched = True
        if not matched and meta.name and meta.name.casefold() in folded:
            pos = folded.find(meta.name.casefold())
            if pos >= 0:
                hits.append((pos, pos + len(meta.name), sym))
    hits.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    ordered: list[str] = []
    last_end = -1
    for start, end, sym in hits:
        if start >= last_end:
            last_end = end
            if sym not in ordered:
                ordered.append(sym)
    return ordered


def _join_names(names: list[str]) -> str:
    if not names:
        return "none"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _unavailable_impact_result(data: _SolutionImpactData) -> ImpactAnalysisResult:
    cited = [f.evidence_id for f in (data.avail_fact, data.solver_status_fact) if f is not None]
    reason = ""
    if data.avail_fact is not None:
        reason = str(data.avail_fact.value.get("reason") or "")
    detail = (
        f"Local impact analysis and trade-off ranking are unavailable for solution {data.sol_num} because "
        "XNIMBUS has no reliable Lagrange multipliers for this solution."
    )
    if reason == "actual_solver_unknown":
        detail = (
            f"Local impact analysis and trade-off ranking are unavailable for solution {data.sol_num} because "
            "the actual solver is unknown, so its multipliers cannot be verified."
        )
    elif data.solver_status_fact is not None and data.solver_status_fact.value.get("success") is False:
        detail = (
            f"Local impact analysis is unavailable for solution {data.sol_num} because the solver did not "
            "reach optimality."
        )
    return ImpactAnalysisResult(
        kind="unavailable",
        summary_text=detail,
        detail_sentences=[f"You can still inspect the objective values or decision inputs of solution {data.sol_num}."],
        data_table=None,
        cited_evidence_ids=cited,
        follow_up_questions=[
            f"Explain solution {data.sol_num} in plain language",
            f"What inputs produced solution {data.sol_num}?",
        ],
        is_local_estimate=False,
    )


def _impact_overview(data: _SolutionImpactData) -> ImpactAnalysisResult:
    active_ranked = sorted(
        data.active_symbols,
        key=lambda sym: abs(data.multipliers[sym][0]) if sym in data.multipliers else 0.0,
        reverse=True,
    )
    inactive = [sym for sym in data.objectives if sym not in active_ranked]
    name_of = lambda s: data.objectives[s].name if s in data.objectives else s  # noqa: E731

    active_names = [name_of(s) for s in active_ranked]
    inactive_names = [name_of(s) for s in inactive]
    top_sym = active_ranked[0]
    top_name = name_of(top_sym)

    if inactive_names:
        summary = (
            f"In solution {data.sol_num}, the objectives that influence local trade-offs are "
            f"{_join_names(active_names)} (strongest impact: {top_name}); "
            f"{_join_names(inactive_names)} currently have little impact on local trade-offs."
        )
    else:
        summary = (
            f"In solution {data.sol_num}, all objectives influence local trade-offs: "
            f"{_join_names(active_names)} (strongest impact: {top_name})."
        )

    details: list[str] = [
        "Impact strength reflects each objective's active KKT multiplier magnitude around this solution; "
        "inactive objectives have near-zero multipliers here."
    ]
    if inactive_names:
        details.append(
            f"Because {_join_names(inactive_names)} sit outside the active trade-off set here, changing them "
            "has little reliable local trade-off estimate in XNIMBUS."
        )

    rows: list[dict[str, str]] = []
    for rank, sym in enumerate(active_ranked, start=1):
        mult_val = data.multipliers[sym][0] if sym in data.multipliers else 0.0
        rows.append(
            {
                "objective": name_of(sym),
                "status": "Active",
                "multiplier": num(abs(mult_val)),
                "rank": f"#{rank}",
            }
        )
    for sym in inactive:
        rows.append(
            {
                "objective": name_of(sym),
                "status": "Little impact",
                "multiplier": "—",
                "rank": "—",
            }
        )

    table = DataTableBlock(
        title=f"Impact analysis (Solution {data.sol_num})",
        columns=[
            DataTableColumn(key="objective", label="Objective"),
            DataTableColumn(key="status", label="Role"),
            DataTableColumn(key="multiplier", label="Impact |λ|", align="right"),
            DataTableColumn(key="rank", label="Rank", align="right"),
        ],
        rows=rows,
        footnote="Sorted from strongest to weakest local impact based on effective KKT multipliers.",
    )

    cited = [
        *([data.prob_eid] if data.prob_eid else []),
        *([data.avail_fact.evidence_id] if data.avail_fact else []),
        *(data.active_eids[s] for s in active_ranked if s in data.active_eids),
        *(data.multipliers[s][1] for s in active_ranked if s in data.multipliers),
    ]
    return ImpactAnalysisResult(
        kind="impact_overview",
        summary_text=summary,
        detail_sentences=details,
        data_table=table,
        cited_evidence_ids=list(dict.fromkeys(cited)),
        follow_up_questions=[
            f"Show the trade-off ranking if I improve {top_name}",
            f"How can I improve {top_name}?",
            f"What if I improve {top_name} slightly?",
        ],
        is_local_estimate=True,
    )


def _resolve_ranking_target(
    message: str,
    data: _SolutionImpactData,
    history: Sequence[Any],
) -> tuple[str | None, str | None]:
    """Pick ``(target_symbol, avoided_partner_symbol)`` for trade-off ranking queries."""
    mentioned = _find_mentioned_symbols(message, data.objectives)

    # Check phrasing like "If I don't want to impair RFish, which objective..."
    avoid_match = re.search(
        r"\b(?:do\s+not|don'?t)\s+want\s+to\s+(?:impair|worsen|hurt)\s+(.+?)(?:[,;?]|$)",
        message,
        re.IGNORECASE,
    )
    avoided: str | None = None
    if avoid_match:
        avoid_hits = _find_mentioned_symbols(avoid_match.group(1), data.objectives)
        avoided = avoid_hits[0] if avoid_hits else None

    target = next((s for s in mentioned if s != avoided), None)
    if target is None and history:
        for turn in reversed(history):
            content = getattr(turn, "content", "") or ""
            prev_hits = _find_mentioned_symbols(content, data.objectives)
            candidate = next((s for s in prev_hits if s != avoided), None)
            if candidate is not None:
                target = candidate
                break

    if target is None and data.active_symbols:
        # Default to strongest active objective (excluding avoided one if possible).
        ranked = sorted(
            data.active_symbols,
            key=lambda s: abs(data.multipliers[s][0]) if s in data.multipliers else 0.0,
            reverse=True,
        )
        target = next((s for s in ranked if s != avoided), ranked[0])
    return target, avoided


def _strength_label(rank: int | None) -> str:
    if rank is None:
        return "Minor"
    if rank == 1:
        return "Strong"
    if rank == 2:  # noqa: PLR2004
        return "Moderate"
    return "Slight"


def _build_ranking_rows(
    data: _SolutionImpactData,
    target_meta: _ObjMeta,
    active_partners: list[tuple[str, float, EvidenceFact]],
    inactive_partners: list[str],
) -> tuple[list[dict[str, str]], list[str], list[str]]:
    rows: list[dict[str, str]] = []
    outside_warnings: list[str] = []
    tf_eids: list[str] = []
    for idx, (sym, mag, tf) in enumerate(active_partners, start=1):
        tf_eids.append(tf.evidence_id)
        partner = data.objectives[sym]
        outside = partner.span is not None and mag > partner.span
        if outside and partner.span is not None:
            outside_warnings.append(
                f"Warning: improving {target_meta.name} by 1 unit implies ~{num(mag)} change in {partner.name}, "
                f"which exceeds {partner.name}'s full ideal-nadir span of {num(partner.span)}; use a much smaller step."
            )
        impair_sign = "-" if partner.maximize else "+"
        rows.append(
            {
                "objective": partner.name,
                "strength": f"#{idx} · {_strength_label(idx)}",
                "rate": f"{impair_sign}{num(mag)}",
                "note": "Exceeds range" if outside else "Within range",
            }
        )
    for sym in inactive_partners:
        name = data.objectives[sym].name if sym in data.objectives else sym
        rows.append({"objective": name, "strength": "Minor", "rate": "—", "note": "Little impact"})
    return rows, outside_warnings, tf_eids


def _tradeoff_ranking(
    message: str,
    data: _SolutionImpactData,
    history: Sequence[Any],
) -> ImpactAnalysisResult:
    target_sym, avoided_sym = _resolve_ranking_target(message, data, history)
    name_of = lambda s: data.objectives[s].name if s in data.objectives else s  # noqa: E731
    if target_sym is None or target_sym not in data.objectives:
        return _impact_overview(data)

    target_meta = data.objectives[target_sym]
    if target_sym not in data.active_symbols:
        active_names = [name_of(s) for s in data.active_symbols]
        cited = [
            *([data.prob_eid] if data.prob_eid else []),
            *([data.avail_fact.evidence_id] if data.avail_fact else []),
            *(data.active_eids[s] for s in data.active_symbols if s in data.active_eids),
        ]
        top_active = name_of(data.active_symbols[0])
        return ImpactAnalysisResult(
            kind="tradeoff_ranking",
            summary_text=(
                f"{target_meta.name} is not active in solution {data.sol_num}, so it has only minor / "
                f"unreliable local trade-offs here. Active local objectives: {_join_names(active_names)}."
            ),
            detail_sentences=[
                f"Because {target_meta.name} has little local impact at solution {data.sol_num}, XNIMBUS cannot "
                "rank reliable per-unit trade-off rates for improving it here."
            ],
            data_table=None,
            cited_evidence_ids=list(dict.fromkeys(cited)),
            follow_up_questions=[
                f"Show the trade-off ranking if I improve {top_active}",
                f"Show impact analysis for solution {data.sol_num}",
            ],
            is_local_estimate=True,
        )

    active_partners = [
        (sym, abs(float(tf.value["value"])), tf)
        for sym in data.active_symbols
        if sym != target_sym
        and (tf := data.tradeoffs.get((target_sym, sym))) is not None
        and isinstance(tf.value.get("value"), (int, float))
        and not isinstance(tf.value.get("value"), bool)
    ]
    if not active_partners:
        return _impact_overview(data)

    active_partners.sort(key=lambda item: item[1], reverse=True)
    inactive_partners = [sym for sym in data.objectives if sym != target_sym and sym not in data.active_symbols]
    rows, outside_warnings, tf_eids = _build_ranking_rows(data, target_meta, active_partners, inactive_partners)
    cited = [
        *([data.prob_eid] if data.prob_eid else []),
        *([data.avail_fact.evidence_id] if data.avail_fact else []),
        *(data.active_eids[s] for s in data.active_symbols if s in data.active_eids),
        *tf_eids,
    ]

    top_sym, top_mag, _ = active_partners[0]
    top_name = name_of(top_sym)
    lower_active_syms = [s for s, _, _ in active_partners[1:]]

    target_step = "+1" if target_meta.maximize else "-1"
    summary = (
        f"When improving {target_meta.name} in solution {data.sol_num}, {top_name} has the strongest local "
        f"trade-off (~{num(top_mag)} units impaired per {target_step} unit of {target_meta.name})."
    )
    details: list[str] = []
    if len(active_partners) >= 2:  # noqa: PLR2004
        ranked_desc = ", ".join(
            f"{name_of(s)} ({_strength_label(i).lower()}, ~{num(m)})"
            for i, (s, m, _) in enumerate(active_partners, start=1)
        )
        details.append(f"Active trade-off ranking: {ranked_desc}.")
    if avoided_sym == top_sym and lower_active_syms:
        lowest_name = name_of(lower_active_syms[-1])
        details.append(
            f"If you do not want to impair {top_name}, choosing {lowest_name} (lower-ranked) usually means a "
            "smaller local impact."
        )
    elif lower_active_syms:
        lowest_name = name_of(lower_active_syms[-1])
        details.append(
            f"If you do not want to impair {top_name}, lower-ranked {lowest_name} usually means a smaller local impact."
        )
    elif inactive_partners:
        details.append(
            f"{_join_names([name_of(s) for s in inactive_partners])} have minor / little local impact in this solution."
        )
    details.extend(outside_warnings)

    table = DataTableBlock(
        title=f"Trade-off ranking for {target_meta.name} (Solution {data.sol_num})",
        columns=[
            DataTableColumn(key="objective", label="Partner objective"),
            DataTableColumn(key="strength", label="Strength"),
            DataTableColumn(key="rate", label=f"Per {target_step} unit", align="right"),
            DataTableColumn(key="note", label="Range check"),
        ],
        rows=rows,
        footnote="Local rates hold near this solution only; ranked from strongest to weakest impairment.",
    )

    return ImpactAnalysisResult(
        kind="tradeoff_ranking",
        summary_text=summary,
        detail_sentences=details,
        data_table=table,
        cited_evidence_ids=list(dict.fromkeys(cited)),
        follow_up_questions=[
            f"Improve {target_meta.name} slightly",
            f"Improve {target_meta.name} more",
            f"Show impact analysis for solution {data.sol_num}",
        ],
        is_local_estimate=True,
    )


def advise_impact_analysis(
    message: str,
    context: EvidenceContext,
    focus_solution_index: int | None = None,
    history: Sequence[Any] = (),
) -> ImpactAnalysisResult | None:
    """Answer XNIMBUS Impact Analysis and Trade-off Ranking questions deterministically."""
    if not is_impact_analysis_query(message):
        return None
    sol_idx = 0 if focus_solution_index is None else focus_solution_index
    data = _load_solution_impact_data(context, sol_idx)
    if not data.objectives:
        return None

    avail_ok = data.avail_fact is None or bool(data.avail_fact.value.get("available"))
    solver_ok = data.solver_status_fact is None or data.solver_status_fact.value.get("success") is not False
    if not solver_ok or not avail_ok or len(data.active_symbols) < 2 or not data.tradeoffs:  # noqa: PLR2004
        return _unavailable_impact_result(data)

    if _TRADEOFF_RANKING_HINT.search(message):
        return _tradeoff_ranking(message, data, history)
    return _impact_overview(data)
