"""Tests for deterministic Impact Analysis & Trade-off Ranking (Dec 17 XNIMBUS parity)."""

from pathlib import Path

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import GroundedChatService, HistoryTurn

_RIVER_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context


def _impact_context(
    *,
    available: bool = True,
    multipliers: dict[str, float] | None = None,
    active: tuple[str, ...] = ("f_1", "f_3", "f_4"),
    t13: float = -20.0,
    t14: float = -1.5,
) -> EvidenceContext:
    """Build a synthetic 4-objective context modeled on River Pollution with configurable KKT multipliers."""
    mults = multipliers or {"f_1": 0.40, "f_2": 0.0, "f_3": 0.15, "f_4": 0.65}
    meta = [
        {"symbol": "f_1", "name": "WQCity", "maximize": True, "ideal": 6.34, "nadir": 4.75},
        {"symbol": "f_2", "name": "WQBorder", "maximize": True, "ideal": 3.44, "nadir": 2.85},
        {"symbol": "f_3", "name": "RFish", "maximize": True, "ideal": 7.50, "nadir": 0.32},
        {"symbol": "f_4", "name": "CityTax", "maximize": True, "ideal": 0.0, "nadir": -9.70},
    ]
    currents = {"f_1": 6.18, "f_2": 3.24, "f_3": 5.01, "f_4": -3.35}
    facts = [
        EvidenceFact(
            evidence_id="state-1-problem-context",
            kind="problem_context",
            value={"name": "River", "objectives": meta},
            source={"state_id": 1},
        ),
        EvidenceFact(
            evidence_id="state-1-solution-0-solver-status",
            kind="solver_status",
            value={"success": True, "message": "Optimal"},
            source={"state_id": 1, "solution_index": 0},
        ),
        EvidenceFact(
            evidence_id="state-1-solution-0-explanation-availability",
            kind="explanation_availability",
            value={
                "available": available,
                "reason": "reliable_local_tradeoffs_available" if available else "missing_lagrange_multipliers",
            },
            source={"state_id": 1, "solution_index": 0},
        ),
    ]
    for sym, cur in currents.items():
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-objective-{sym}",
                kind="objective_value",
                value={"symbol": sym, "name": next(m["name"] for m in meta if m["symbol"] == sym), "value": cur},
                source={"state_id": 1, "solution_index": 0},
            )
        )
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-multiplier-{sym}",
                kind="lagrange_multiplier",
                value={
                    "symbol": sym,
                    "value": mults[sym],
                    "raw_value": mults[sym],
                    "reliable_for_tradeoffs": sym in active,
                },
                source={"state_id": 1, "solution_index": 0},
            )
        )
    if available:
        for sym in active:
            facts.append(
                EvidenceFact(
                    evidence_id=f"state-1-solution-0-active-{sym}",
                    kind="active_objective",
                    value={"symbol": sym, "name": next(m["name"] for m in meta if m["symbol"] == sym)},
                    source={"state_id": 1, "solution_index": 0},
                )
            )
        for col, rate in (("f_3", t13), ("f_4", t14)):
            if "f_1" in active and col in active:
                facts.append(
                    EvidenceFact(
                        evidence_id=f"state-1-solution-0-tradeoff-row-f_1-column-{col}",
                        kind="tradeoff",
                        value={"row_symbol": "f_1", "column_symbol": col, "value": rate, "local": True},
                        source={"state_id": 1, "solution_index": 0},
                    )
                )
                facts.append(
                    EvidenceFact(
                        evidence_id=f"state-1-solution-0-tradeoff-row-{col}-column-f_1",
                        kind="tradeoff",
                        value={"row_symbol": col, "column_symbol": "f_1", "value": 1.0 / rate, "local": True},
                        source={"state_id": 1, "solution_index": 0},
                    )
                )
    return EvidenceContext(state_id=1, facts=facts)


def test_impact_analysis_overview_ranks_active_and_names_little_impact() -> None:
    """Impact analysis ranks active objectives by |multiplier| and identifies inactive ones."""
    ctx = _impact_context()
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Show impact analysis for solution 1",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.reason == "deterministic_impact_analysis:impact_overview"
    assert "CityTax" in outcome.answer.answer
    assert "WQBorder currently have little impact" in outcome.answer.answer
    assert outcome.presentation is not None and outcome.presentation.data_table is not None
    rows = outcome.presentation.data_table.rows
    assert rows[0]["objective"] == "CityTax"
    assert rows[0]["rank"] == "#1"
    assert rows[-1]["objective"] == "WQBorder"
    assert rows[-1]["status"] == "Little impact"


def test_tradeoff_ranking_orders_strong_moderate_minor_and_flags_outside_range() -> None:
    """Trade-off ranking reproduces strong/moderate/minor labels, guidance tip, and span warning."""
    ctx = _impact_context(t13=-20.0, t14=-1.5)
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Show the trade-off ranking if I improve WQCity",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.reason == "deterministic_impact_analysis:tradeoff_ranking"
    assert "RFish has the strongest local trade-off" in outcome.answer.answer
    assert "lower-ranked CityTax" in outcome.answer.answer
    assert "Warning:" in outcome.answer.answer
    assert "exceeds RFish's full ideal-nadir span" in outcome.answer.answer
    assert outcome.presentation is not None and outcome.presentation.data_table is not None
    rows = outcome.presentation.data_table.rows
    assert rows[0]["objective"] == "RFish"
    assert rows[0]["strength"] == "#1 · Strong"
    assert rows[0]["note"] == "Exceeds range"
    assert rows[1]["objective"] == "CityTax"
    assert rows[1]["strength"] == "#2 · Moderate"
    assert rows[2]["objective"] == "WQBorder"
    assert rows[2]["strength"] == "Minor"


def test_tradeoff_ranking_for_inactive_objective_reports_minor_tradeoffs() -> None:
    """Asking for trade-off ranking on an inactive objective reports minor/little impact clearly."""
    ctx = _impact_context()
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Show trade-off ranking if I improve WQBorder",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.reason == "deterministic_impact_analysis:tradeoff_ranking"
    assert "not active" in outcome.answer.answer
    assert "minor" in outcome.answer.answer


def test_impact_analysis_unavailable_when_multipliers_missing() -> None:
    """When KKT multipliers are unavailable, impact analysis abstains cleanly with explanation."""
    ctx = _impact_context(available=False)
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Which objectives have the strongest impact in solution 1?",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "deterministic_impact_analysis:unavailable"
    assert "unavailable" in outcome.answer.answer


def test_river_context_followup_lower_ranked_impair_question() -> None:
    """Follow-up asking which lower-ranked objective to impair resolves target from history."""
    ctx = _impact_context()
    history = [
        HistoryTurn(role="user", content="Show trade-off ranking for WQCity"),
        HistoryTurn(role="assistant", content="When improving WQCity, RFish has the strongest local trade-off."),
    ]
    outcome = GroundedChatService(client=None, mode="template").respond(
        "If I don't want to impair RFish, which lower-ranked objective has a smaller local impact?",
        context=ctx,
        profile=None,
        history=history,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.reason == "deterministic_impact_analysis:tradeoff_ranking"
    assert "choosing CityTax (lower-ranked)" in outcome.answer.answer


def test_tradeoff_ranking_respects_mixed_max_min_signs() -> None:
    """Minimized target uses 'Per -1 unit' header and partner signs reflect each partner's sense."""
    meta = [
        {"symbol": "f_1", "name": "Cost", "maximize": False, "ideal": 10.0, "nadir": 100.0},
        {"symbol": "f_2", "name": "Emissions", "maximize": False, "ideal": 0.0, "nadir": 50.0},
        {"symbol": "f_3", "name": "Quality", "maximize": True, "ideal": 10.0, "nadir": 0.0},
    ]
    facts = [
        EvidenceFact(
            evidence_id="state-1-problem-context",
            kind="problem_context",
            value={"name": "Mixed", "objectives": meta},
            source={"state_id": 1},
        ),
        EvidenceFact(
            evidence_id="state-1-solution-0-explanation-availability",
            kind="explanation_availability",
            value={"available": True, "reason": "reliable_local_tradeoffs_available"},
            source={"state_id": 1, "solution_index": 0},
        ),
    ]
    for sym, cur, mult in (("f_1", 50.0, 0.5), ("f_2", 20.0, 0.4), ("f_3", 6.0, 0.3)):
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-objective-{sym}",
                kind="objective_value",
                value={"symbol": sym, "name": next(m["name"] for m in meta if m["symbol"] == sym), "value": cur},
                source={"state_id": 1, "solution_index": 0},
            )
        )
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-multiplier-{sym}",
                kind="lagrange_multiplier",
                value={"symbol": sym, "value": mult, "raw_value": mult, "reliable_for_tradeoffs": True},
                source={"state_id": 1, "solution_index": 0},
            )
        )
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-active-{sym}",
                kind="active_objective",
                value={"symbol": sym, "name": next(m["name"] for m in meta if m["symbol"] == sym)},
                source={"state_id": 1, "solution_index": 0},
            )
        )
    facts.extend(
        [
            EvidenceFact(
                evidence_id="state-1-solution-0-tradeoff-row-f_1-column-f_2",
                kind="tradeoff",
                value={"row_symbol": "f_1", "column_symbol": "f_2", "value": -2.5, "local": True},
                source={"state_id": 1, "solution_index": 0},
            ),
            EvidenceFact(
                evidence_id="state-1-solution-0-tradeoff-row-f_1-column-f_3",
                kind="tradeoff",
                value={"row_symbol": "f_1", "column_symbol": "f_3", "value": -1.2, "local": True},
                source={"state_id": 1, "solution_index": 0},
            ),
        ]
    )
    ctx = EvidenceContext(state_id=1, facts=facts)
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Show the trade-off ranking if I improve Cost",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert "per -1 unit of Cost" in outcome.answer.answer
    assert outcome.presentation is not None and outcome.presentation.data_table is not None
    table = outcome.presentation.data_table
    assert table.columns[2].label == "Per -1 unit"
    by_name = {row["objective"]: row["rate"] for row in table.rows}
    assert by_name["Emissions"] == "+2.50"
    assert by_name["Quality"] == "-1.20"
