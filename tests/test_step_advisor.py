"""Tests for the deterministic KKT step & draft-move advisor (Pillar 2)."""

from pathlib import Path

import pytest

from desdeo.api.evaluation import BenchmarkFile
from desdeo.api.evidence import EvidenceContext, EvidenceFact
from desdeo.api.grounded_chat import GroundedChatService, HistoryTurn
from desdeo.api.step_advisor import advise_step

_RIVER_CONTEXT = BenchmarkFile.model_validate_json(
    (Path(__file__).resolve().parents[1] / "datasets" / "xnimbus_chat_benchmark_v6.json").read_text(encoding="utf-8")
).context


def _mixed_context(  # noqa: PLR0913 - test fixture factory
    *,
    dirs: tuple[bool, bool, bool] = (True, False, False),
    currents: tuple[float, float, float] = (5.0, 50.0, 20.0),
    ideals: tuple[float, float, float] = (10.0, 10.0, 5.0),
    nadirs: tuple[float, float, float] = (0.0, 100.0, 45.0),
    active: tuple[str, ...] = ("f_1", "f_2", "f_3"),
    t12: float = -4.0,
    t13: float = -2.0,
    solver_success: bool = True,
) -> EvidenceContext:
    """Synthetic mixed max/min + 3-active-objective fixture (Statistician spec §2.3)."""
    names = {"f_1": "Quality", "f_2": "TotalCost", "f_3": "Latency"}
    obj_list = [
        {"symbol": sym, "name": names[sym], "maximize": d, "ideal": hi, "nadir": lo}
        for sym, d, hi, lo in zip(("f_1", "f_2", "f_3"), dirs, ideals, nadirs, strict=True)
    ]
    facts = [
        EvidenceFact(
            evidence_id="state-1-problem-context",
            kind="problem_context",
            value={"name": "MixedTest", "objectives": obj_list},
            source={"state_id": 1},
        ),
        EvidenceFact(
            evidence_id="state-1-solution-0-solver-status",
            kind="solver_status",
            value={"success": solver_success, "message": "Optimal" if solver_success else "Failed"},
            source={"state_id": 1, "solution_index": 0},
        ),
        EvidenceFact(
            evidence_id="state-1-solution-0-explanation-availability",
            kind="explanation_availability",
            value={"available": len(active) >= 2, "reason": "reliable_local_tradeoffs_available"},
            source={"state_id": 1, "solution_index": 0},
        ),
    ]
    for sym, cur in zip(("f_1", "f_2", "f_3"), currents, strict=True):
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-objective-{sym}",
                kind="objective_value",
                value={"symbol": sym, "name": names[sym], "value": cur},
                source={"state_id": 1, "solution_index": 0},
            )
        )
    for sym in active:
        facts.append(
            EvidenceFact(
                evidence_id=f"state-1-solution-0-active-{sym}",
                kind="active_objective",
                value={"symbol": sym, "name": names[sym]},
                source={"state_id": 1, "solution_index": 0},
            )
        )
    pairs = [
        ("f_1", "f_2", t12),
        ("f_2", "f_1", 1.0 / t12 if t12 != 0 else 0.0),
        ("f_1", "f_3", t13),
        ("f_3", "f_1", 1.0 / t13 if t13 != 0 else 0.0),
        ("f_2", "f_3", t13 / t12 if t12 != 0 else 0.0),
        ("f_3", "f_2", t12 / t13 if t13 != 0 else 0.0),
    ]
    for r, c, rate in pairs:
        if r in active and c in active:
            facts.append(
                EvidenceFact(
                    evidence_id=f"state-1-solution-0-tradeoff-row-{r}-column-{c}",
                    kind="tradeoff",
                    value={"row_symbol": r, "column_symbol": c, "value": rate, "local": True},
                    source={"state_id": 1, "solution_index": 0},
                )
            )
    return EvidenceContext(state_id=1, facts=facts)


@pytest.mark.parametrize(
    ("dirs", "ideals", "nadirs", "expected_delta_j"),
    [
        # MAX -> MAX: improve f_1 (+0.2) worsens f_2 (decreases by 0.8 -> -0.8)
        ((True, True, True), (10.0, 100.0, 45.0), (0.0, 10.0, 5.0), -0.8),
        # MIN -> MIN: improve f_1 (-0.2) worsens f_2 (increases by 0.8 -> +0.8)
        ((False, False, False), (0.0, 10.0, 5.0), (10.0, 100.0, 45.0), +0.8),
        # MAX -> MIN: improve f_1 (+0.2) worsens f_2 (increases by 0.8 -> +0.8)
        ((True, False, False), (10.0, 10.0, 5.0), (0.0, 100.0, 45.0), +0.8),
        # MIN -> MAX: improve f_1 (-0.2) worsens f_2 (decreases by 0.8 -> -0.8)
        ((False, True, True), (0.0, 100.0, 45.0), (10.0, 10.0, 5.0), -0.8),
    ],
)
def test_exact_sign_convention_across_all_four_max_min_pairs(
    dirs: tuple[bool, bool, bool],
    ideals: tuple[float, float, float],
    nadirs: tuple[float, float, float],
    expected_delta_j: float,
) -> None:
    """delta_j = sigma_i * sigma_j * T_ij * delta_i holds for all 4 max/min combinations."""
    ctx = _mixed_context(dirs=dirs, ideals=ideals, nadirs=nadirs, active=("f_1", "f_2"), t12=-4.0)
    res = advise_step("If I improve Quality by 0.2, what happens to TotalCost?", ctx, focus_solution_index=0)
    assert res is not None and res.move is not None
    proj = res.move.projections[0]
    assert proj.symbol == "f_2"
    assert proj.delta == pytest.approx(expected_delta_j, abs=1e-6)
    assert res.move.locality_tier == "local"
    # Valid NIMBUS classification: >=1 improve, >=1 impair
    classes = {c.symbol: c.nimbus_class for c in res.move.classification}
    assert classes["f_1"] == "Improve until"
    assert classes["f_2"] == "Impair until"
    assert classes["f_3"] == "Keep constant at"


def test_river_pollution_local_step_and_steep_rate_joint_locality() -> None:
    """River pollution steep rate (~20.69) triggers joint rho_max locality tiers properly."""
    # Small step: WQCity +0.01 -> RFish ~ -0.207 (rho_3 = 0.207/7.18 = 2.9% <= 5% -> Tier 1 local)
    small = advise_step("If I improve WQCity by 0.01, what happens to RFish?", _RIVER_CONTEXT, 0)
    assert small is not None and small.move is not None
    assert small.move.locality_tier == "local"
    assert small.move.projections[0].delta < 0

    # Moderate step: WQCity +0.05 -> RFish ~ -1.03 (rho_3 ~ 14.4% -> Tier 2 rough_local warning)
    med = advise_step("If I improve WQCity by 0.05, what happens to RFish?", _RIVER_CONTEXT, 0)
    assert med is not None and med.move is not None
    assert med.move.locality_tier == "rough_local"
    assert any("Large step" in w for w in med.move.warnings)

    # Large step inside ideal: WQCity +0.08 -> 6.33 <= 6.34, RFish ~ -1.65 (rho_3 ~ 23% > 20% -> Tier 3 capped)
    big = advise_step("If I improve WQCity by 0.08, what happens to RFish?", _RIVER_CONTEXT, 0)
    assert big is not None and big.move is not None
    assert big.move.locality_tier == "capped_exploratory"
    assert big.move.requested_target is not None
    assert abs(big.move.delta) < 0.08


def test_three_active_objectives_enforces_ceteris_paribus_and_mutually_exclusive_options() -> None:
    """With |A|>=3, naming one objective yields mutually exclusive partner options and ceteris paribus note."""
    ctx = _mixed_context(active=("f_1", "f_2", "f_3"), t12=-4.0, t13=-2.0)
    res = advise_step("How can I improve Quality by 0.2?", ctx, 0)
    assert res is not None and res.move is not None
    assert res.move.mutually_exclusive_options is True
    assert len(res.move.projections) == 2
    assert res.move.ceteris_paribus_objectives == ["Latency"]
    assert any("fixed" in d for d in res.detail_sentences)


def test_bound_violations_and_abstentions() -> None:
    """Exceeding ideal, contradicting direction, inactive objective, and failed solver all abstain safely."""
    ctx = _mixed_context(active=("f_1", "f_2"))

    # Target beyond ideal (10.0)
    over_ideal = advise_step("How can I get Quality to 12.0?", ctx, 0)
    assert over_ideal is not None and over_ideal.move is None
    assert over_ideal.abstention_reason == "target_exceeds_ideal"

    # Contradictory verb: "improve Quality to 3.0" when current is 5.0 and higher is better
    contra = advise_step("Improve Quality to 3.0", ctx, 0)
    assert contra is not None and contra.move is None
    assert contra.abstention_reason == "contradictory_target_direction"

    # Inactive objective (f_3 not in active)
    inactive = advise_step("If I improve Latency by 1.0, what happens?", ctx, 0)
    assert inactive is not None and inactive.move is None
    assert inactive.abstention_reason == "inactive_or_degenerate_objective"

    # Failed solver
    failed_ctx = _mixed_context(active=("f_1", "f_2"), solver_success=False)
    failed = advise_step("If I improve Quality by 0.2, what happens?", failed_ctx, 0)
    assert failed is not None and failed.move is None
    assert failed.abstention_reason == "solver_not_optimal"


def test_projected_nadir_violation_clamps_nimbus_level() -> None:
    """When projected partner crosses nadir, NIMBUS uses 'Change freely' with a nadir bound warning."""
    # f_2 minimized, current 98, nadir 100 -> headroom_worsen = 2; delta_1 = +0.6 gives +2.4 -> 100.4 > 100.
    ctx = _mixed_context(
        dirs=(True, False, False),
        currents=(5.0, 98.0, 20.0),
        ideals=(10.0, 10.0, 5.0),
        nadirs=(0.0, 100.0, 45.0),
        active=("f_1", "f_2"),
        t12=-4.0,
    )
    res = advise_step("If I improve Quality by 0.6, what happens to TotalCost?", ctx, 0)
    assert res is not None and res.move is not None
    proj = res.move.projections[0]
    assert proj.bound_warning is not None
    assert proj.clamped_level == 100.0
    partner_cls = next(c for c in res.move.classification if c.symbol == "f_2")
    assert partner_cls.nimbus_class == "Change freely"
    assert partner_cls.level is None


@pytest.mark.parametrize(
    "question",
    [
        "How much does RFish worsen if I improve WQCity by 0.01?",
        "How much does RFish drop if I increase WQCity by 0.01?",
        "What if I sacrifice RFish to improve WQCity by 0.01?",
    ],
)
def test_two_clause_queries_preserve_target_sign(question: str) -> None:
    """A worsening verb in an earlier clause must not flip the sign of 'improve WQCity by 0.01'."""
    res = advise_step(question, _RIVER_CONTEXT, 0)
    assert res is not None and res.move is not None
    assert res.move.target_symbol == "f_1"
    assert res.move.delta == pytest.approx(0.01, abs=1e-9)
    assert res.move.projections[0].symbol == "f_3"
    assert res.move.projections[0].delta < 0


def test_mixed_max_min_calculation_step_displays_direction_flip() -> None:
    """Calculation steps show '(-1) *' and '[max/min direction flip]' when max/min directions differ."""
    ctx = _mixed_context(dirs=(True, False, False), active=("f_1", "f_2"), t12=-4.0)
    res = advise_step("If I improve Quality by 0.2, what happens to TotalCost?", ctx, 0)
    assert res is not None and res.move is not None
    step0 = res.move.calculation_steps[0]
    assert "(-1) *" in step0
    assert "[max/min direction flip]" in step0


def test_percentage_delta_abstains_instead_of_treating_as_raw_units() -> None:
    """Percentage deltas ('by 5%') abstain with percentage_delta_unsupported rather than raw units."""
    res = advise_step("If I improve WQCity by 5%, what happens to RFish?", _RIVER_CONTEXT, 0)
    assert res is not None and res.move is None
    assert res.abstention_reason == "percentage_delta_unsupported"


@pytest.mark.parametrize(
    "question",
    [
        "If I give up 0.5 of RFish, how much does WQCity improve?",
        "What if I allow RFish to worsen by 0.5 to help WQCity?",
    ],
)
def test_inverse_sacrifice_budget_phrasings(question: str) -> None:
    """Prefix-amount and 'allow X to worsen by' phrasings parse and project partner improvement."""
    res = advise_step(question, _RIVER_CONTEXT, 0)
    assert res is not None and res.move is not None
    assert res.move.target_symbol == "f_3"
    assert res.move.delta == pytest.approx(-0.5, abs=1e-9)
    assert res.move.projections[0].symbol == "f_1"
    assert res.move.projections[0].delta > 0


def test_three_mention_query_does_not_fail_with_same_objective() -> None:
    """Naming three objectives ('Between WQCity and WQBorder, if I relax RFish by 0.5') stays valid."""
    res = advise_step("Between WQCity and WQBorder, if I relax RFish by 0.5, what happens?", _RIVER_CONTEXT, 0)
    assert res is not None
    assert res.abstention_reason != "same_objective"
    assert res.move is not None
    assert res.move.target_symbol == "f_3"


def test_imperative_step_query_runs_end_to_end() -> None:
    """Direct imperative step query ('Improve WQCity by 0.01') produces a DraftMove through GroundedChatService."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Improve WQCity by 0.01",
        context=_RIVER_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None
    assert outcome.presentation.draft_move is not None
    assert outcome.presentation.draft_move.target_symbol == "f_1"


def test_partner_at_nadir_abstains_with_zero_headroom() -> None:
    """When the only worsening partner is already at its nadir, abstain with partner_at_nadir."""
    ctx = _mixed_context(
        dirs=(True, False, False),
        currents=(5.0, 100.0, 20.0),
        ideals=(10.0, 10.0, 5.0),
        nadirs=(0.0, 100.0, 45.0),
        active=("f_1", "f_2"),
        t12=-4.0,
    )
    res = advise_step("If I improve Quality by 0.2, what happens to TotalCost?", ctx, 0)
    assert res is not None and res.move is None
    assert res.abstention_reason == "partner_at_nadir"


def test_small_step_uses_adaptive_pair_rounding_and_counter_anchoring_chip() -> None:
    """Small deltas show distinct formatted endpoints and Chip 3 explores the harmed/alternative partner."""
    res = advise_step("If I improve WQCity by 0.005, what happens to RFish?", _RIVER_CONTEXT, 0)
    assert res is not None and res.move is not None
    # Summary endpoints must be distinct (not collapsed to "6.25 to 6.25").
    assert "6.25 to 6.25" not in res.summary_text
    # No "by 0" chips; Chip 3 counter-anchors using RFish rather than WQCity's ideal.
    assert all("by 0?" not in chip and "by 0 " not in chip for chip in res.follow_up_questions)
    assert any("RFish" in chip for chip in res.follow_up_questions)


def test_target_at_ideal_emits_no_zero_step_chip() -> None:
    """When target is already at its ideal, abstain cleanly without generating a 'by 0' chip."""
    ctx = _mixed_context(
        dirs=(True, False, False),
        currents=(10.0, 50.0, 20.0),
        ideals=(10.0, 10.0, 5.0),
        nadirs=(0.0, 100.0, 45.0),
        active=("f_1", "f_2"),
        t12=-4.0,
    )
    res = advise_step("How can I get Quality to 10.5?", ctx, 0)
    assert res is not None and res.move is None
    assert res.abstention_reason == "target_exceeds_ideal"
    assert all("by 0" not in chip for chip in res.follow_up_questions)


def test_negative_max_objective_emits_direction_note() -> None:
    """Negative maximized objective (like CityTax) emits signed_objective_direction_note on coordinate verb."""
    ctx = _mixed_context(
        dirs=(True, True, True),
        currents=(-3.3, 4.0, 5.0),
        ideals=(0.0, 7.5, 10.0),
        nadirs=(-9.7, 0.3, 0.0),
        active=("f_1", "f_2"),
        t12=-1.0,
    )
    res = advise_step("If I decrease Quality by 0.1, what happens to TotalCost?", ctx, 0)
    assert res is not None and res.move is not None
    assert any("negative and maximized" in w for w in res.move.warnings)


def test_natural_language_step_question_end_to_end_with_presentation() -> None:
    """Casual NL query ('if increase water quality city 0.01 how much fish drop') produces DraftMove."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "if increase water quality city 0.01 how much fish drop?",
        context=_RIVER_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None
    assert outcome.presentation.draft_move is not None
    assert outcome.presentation.draft_move.target_symbol == "f_1"
    assert outcome.presentation.is_local_estimate is True
    assert len(outcome.presentation.objective_resolutions) >= 1
    assert outcome.presentation.draft_move.projections[0].symbol == "f_3"


def test_exact_what_if_refusal_is_preserved() -> None:
    """Asking for an 'exact' post-solve value still abstains (v6 wif-03 contract)."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "If I set RFish to 7, what exactly would WQCity be?",
        context=_RIVER_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "exact_prediction_unavailable"


def test_qualitative_preference_active_returns_draft_move_and_negated_scale_note() -> None:
    """'how do i keep city tax low but water quality city high' returns concrete move holding CityTax."""
    active_river = EvidenceContext(
        state_id=10,
        problem_id=4,
        facts=[
            f
            for f in _RIVER_CONTEXT.facts
            if f.evidence_id
            not in {
                "state-1-solution-0-active-f_2",
                "state-1-solution-0-tradeoff-row-f_1-column-f_2",
                "state-1-solution-0-tradeoff-row-f_2-column-f_1",
                "state-1-solution-0-tradeoff-row-f_2-column-f_3",
                "state-1-solution-0-tradeoff-row-f_3-column-f_2",
            }
        ],
    )
    outcome = GroundedChatService(client=None, mode="template").respond(
        "how do i keep CityTax low but WQCity high",
        context=active_river,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.target_symbol == "f_1"
    assert move.target_value > move.current_value
    assert move.projections[0].symbol == "f_3"
    by_sym = {entry.symbol: entry for entry in move.classification}
    assert by_sym["f_4"].nimbus_class == "Keep constant at"
    assert by_sym["f_1"].nimbus_class == "Improve until"
    assert "negative scale" in outcome.answer.answer


def test_qualitative_preference_inactive_returns_concrete_bounds_without_ui_boilerplate() -> None:
    """When target objective is inactive, still give concrete suggested values instead of generic UI text."""
    inactive_river = EvidenceContext(
        state_id=11,
        problem_id=4,
        facts=[
            f
            for f in _RIVER_CONTEXT.facts
            if f.evidence_id
            not in {
                "state-1-solution-0-active-f_1",
                "state-1-solution-0-tradeoff-row-f_1-column-f_2",
                "state-1-solution-0-tradeoff-row-f_1-column-f_3",
                "state-1-solution-0-tradeoff-row-f_2-column-f_1",
                "state-1-solution-0-tradeoff-row-f_3-column-f_1",
            }
        ],
    )
    outcome = GroundedChatService(client=None, mode="template").respond(
        "how do i keep CityTax low but WQCity high",
        context=inactive_river,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.reason == "deterministic_qualitative_guidance"
    assert "Use the sliders or number boxes" not in outcome.answer.answer
    assert "Improve until" in outcome.answer.answer
    assert "Keep constant at" in outcome.answer.answer
    assert "negative scale" in outcome.answer.answer


def test_ui_save_howto_remains_intact() -> None:
    """Pure UI how-to questions still return the interface instructions."""
    outcome = GroundedChatService(client=None, mode="template").respond(
        "How do I save a solution?",
        context=_RIVER_CONTEXT,
        profile=None,
        focus_solution_index=0,
    )
    assert "bookmark icon" in outcome.answer.answer


def test_inactive_qualitative_guidance_attaches_non_kkt_draft_move() -> None:
    """Inactive objective qualitative guidance carries a DraftMove for one-click panel apply."""
    inactive_river = EvidenceContext(
        state_id=11,
        problem_id=4,
        facts=[
            f
            for f in _RIVER_CONTEXT.facts
            if f.evidence_id
            not in {
                "state-1-solution-0-active-f_1",
                "state-1-solution-0-tradeoff-row-f_1-column-f_2",
                "state-1-solution-0-tradeoff-row-f_1-column-f_3",
                "state-1-solution-0-tradeoff-row-f_2-column-f_1",
                "state-1-solution-0-tradeoff-row-f_3-column-f_1",
            }
        ],
    )
    outcome = GroundedChatService(client=None, mode="template").respond(
        "how do i keep CityTax low but WQCity high",
        context=inactive_river,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.is_local_estimate is False
    assert move.projections == []
    assert any(c.symbol == "f_1" and c.nimbus_class == "Improve until" for c in move.classification)
    assert any(c.symbol == "f_4" and c.nimbus_class == "Keep constant at" for c in move.classification)


def test_improve_more_resolves_objective_from_history_and_warns_near_ideal() -> None:
    """Multi-turn 'improve it more' resolves prior target, escalates step, and warns beyond ideal."""
    ctx = _mixed_context(
        dirs=(True, False, False),
        currents=(9.6, 50.0, 20.0),
        ideals=(10.0, 10.0, 5.0),
        nadirs=(0.0, 100.0, 45.0),
        active=("f_1", "f_2"),
        t12=-2.0,
    )
    # Turn 1 sets Quality to 9.85; Turn 2 "improve it more" escalates past 10.0 -> clamped + explicit Warning.
    history = [
        HistoryTurn(role="user", content="How can I improve Quality?"),
        HistoryTurn(role="assistant", content="In solution 1, moving Quality from 9.60 to 9.85 (+0.25)."),
    ]
    outcome = GroundedChatService(client=None, mode="template").respond(
        "improve it more",
        context=ctx,
        profile=None,
        history=history,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.target_symbol == "f_1"
    assert any("higher than its ideal value" in w for w in move.warnings)
    assert "Warning:" in outcome.answer.answer


def test_improve_more_at_ideal_warns_and_abstains_cleanly() -> None:
    """When the objective is already at its ideal (min or max), 'improve more' warns clearly."""
    ctx_min = _mixed_context(
        dirs=(False, True, True),
        currents=(10.0, 5.0, 20.0),
        ideals=(10.0, 10.0, 45.0),
        nadirs=(100.0, 0.0, 5.0),
        active=("f_1", "f_2"),
        t12=-2.0,
    )
    outcome = GroundedChatService(client=None, mode="template").respond(
        "Can I improve Quality more?",
        context=ctx_min,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "abstained"
    assert outcome.reason == "target_exceeds_ideal"
    assert "already at its ideal value" in outcome.answer.answer


def test_minimization_target_below_ideal_warns_explicitly() -> None:
    """Explicit Warning mentions 'lower than its ideal value' when a min objective goes below ideal."""
    ctx = _mixed_context(
        dirs=(False, True, True),
        currents=(50.0, 5.0, 20.0),
        ideals=(10.0, 10.0, 45.0),
        nadirs=(100.0, 0.0, 5.0),
        active=("f_1", "f_2"),
        t12=-2.0,
    )
    res = advise_step("Get Quality to 5.0", ctx, 0)
    assert res is not None and res.move is None
    assert res.abstention_reason == "target_exceeds_ideal"
    assert "Warning:" in res.summary_text and "lower than" in res.summary_text


def _meeting_river_context(*, active: tuple[str, ...] = ("f_2", "f_3", "f_4")) -> EvidenceContext:
    """Fixture matching Dec 17 1pm-2pm meeting River Pollution state 21/22."""
    objs = [
        {"symbol": "f_1", "name": "WQCity", "maximize": True, "ideal": 6.34, "nadir": 4.75},
        {"symbol": "f_2", "name": "WQBorder", "maximize": True, "ideal": 3.44, "nadir": 2.85},
        {"symbol": "f_3", "name": "RFish", "maximize": True, "ideal": 7.5, "nadir": 0.32},
        {"symbol": "f_4", "name": "CityTax", "maximize": True, "ideal": 0.0, "nadir": -9.7},
    ]
    currents = {"f_1": 6.1494, "f_2": 3.0116, "f_3": 5.38, "f_4": -0.773}
    facts = [
        EvidenceFact(
            evidence_id="state-22-problem-context",
            kind="problem_context",
            value={"name": "The river pollution problem", "objectives": objs},
            source={"state_id": 22},
        ),
        EvidenceFact(
            evidence_id="state-22-solution-0-solver-status",
            kind="solver_status",
            value={"success": True, "message": "optimal"},
            source={"state_id": 22, "solution_index": 0},
        ),
        EvidenceFact(
            evidence_id="state-22-solution-0-explanation-availability",
            kind="explanation_availability",
            value={"available": True, "reason": "reliable_local_tradeoffs_available"},
            source={"state_id": 22, "solution_index": 0},
        ),
    ]
    for obj in objs:
        sym = obj["symbol"]
        facts.append(
            EvidenceFact(
                evidence_id=f"state-22-solution-0-objective-{sym}",
                kind="objective_value",
                value={"symbol": sym, "name": obj["name"], "value": currents[sym]},
                source={"state_id": 22, "solution_index": 0},
            )
        )
    for sym in active:
        facts.append(
            EvidenceFact(
                evidence_id=f"state-22-solution-0-active-{sym}",
                kind="active_objective",
                value={"symbol": sym, "name": next(o["name"] for o in objs if o["symbol"] == sym)},
                source={"state_id": 22, "solution_index": 0},
            )
        )
    rates = {
        ("f_2", "f_3"): -131.898,
        ("f_3", "f_2"): -0.00758,
        ("f_2", "f_4"): -7.36,
        ("f_4", "f_2"): -0.1359,
        ("f_3", "f_4"): -0.0558,
        ("f_4", "f_3"): -17.92,
    }
    for (r, c), val in rates.items():
        if r in active and c in active:
            facts.append(
                EvidenceFact(
                    evidence_id=f"state-22-solution-0-tradeoff-row-{r}-column-{c}",
                    kind="tradeoff",
                    value={"row_symbol": r, "column_symbol": c, "value": val, "local": True},
                    source={"state_id": 22, "solution_index": 0},
                )
            )
    return EvidenceContext(state_id=22, facts=facts)


def test_meeting_turn_25_tradeoff_should_i_impair_not_blocked() -> None:
    """Turn [25]: 'how much should i impair city tax' returns verified DraftMove instead of decision_advice."""
    ctx = _meeting_river_context()
    outcome = GroundedChatService(client=None, mode="template").respond(
        "i want improve water quality border, how much should i impair city tax?",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.target_symbol == "f_2"
    assert move.projections[0].symbol == "f_4"


def test_meeting_turn_26_keeping_city_tax_higher_holds_city_tax_constant() -> None:
    """Turn [26]: 'keeping city tax higher' keeps CityTax at Keep constant at and uses RFish instead."""
    ctx = _meeting_river_context()
    outcome = GroundedChatService(client=None, mode="template").respond(
        "how can i improve water quality border but keeping city tax higher?",
        context=ctx,
        profile=None,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.target_symbol == "f_2"
    assert move.projections[0].symbol == "f_3"
    by_sym = {entry.symbol: entry for entry in move.classification}
    assert by_sym["f_4"].nimbus_class == "Keep constant at"
    assert by_sym["f_3"].nimbus_class == "Impair until"


def test_meeting_turn_27_28_instead_of_target_and_rfish_nadir_warning() -> None:
    """Turn [27]->[28]: resolves WQBorder from history, uses 3.2 (not 3.014), warns on RFish nadir."""
    ctx = _meeting_river_context()
    history = [
        HistoryTurn(role="user", content="i want to improve water quality border i am willing to sacrifice in RFish"),
        HistoryTurn(
            role="assistant",
            content="In solution 1, moving WQBorder from 3.012 to 3.014 (+0.00272) corresponds to RFish 5.02.",
        ),
    ]
    outcome = GroundedChatService(client=None, mode="template").respond(
        "instead of 3.014 i want to improve until 3.2, what should i enter for RFish",
        context=ctx,
        profile=None,
        history=history,
        focus_solution_index=0,
    )
    assert outcome.status == "verified"
    assert outcome.presentation is not None and outcome.presentation.draft_move is not None
    move = outcome.presentation.draft_move
    assert move.target_symbol == "f_2"
    assert move.target_value == 3.2
    assert move.projections[0].symbol == "f_3"
    assert any("nadir" in w.lower() for w in move.warnings)
    by_sym = {entry.symbol: entry for entry in move.classification}
    assert by_sym["f_2"].nimbus_class == "Improve until" and by_sym["f_2"].level == 3.2
    assert by_sym["f_3"].nimbus_class == "Change freely"


def test_universal_what_if_phrasings_and_genuine_decision_advice_guard() -> None:
    """Unquantified what-if queries (improve, relax, history pronoun) produce verified DraftMoves cleanly."""
    service = GroundedChatService(client=None, mode="template")
    o1 = service.respond("What if I improve WQCity?", context=_RIVER_CONTEXT, profile=None, focus_solution_index=0)
    assert o1.status == "verified" and o1.presentation and o1.presentation.draft_move
    assert o1.presentation.draft_move.target_symbol == "f_1"
    assert o1.presentation.draft_move.delta > 0

    o2 = service.respond("What if I relax RFish?", context=_RIVER_CONTEXT, profile=None, focus_solution_index=0)
    assert o2.status == "verified" and o2.presentation and o2.presentation.draft_move
    assert o2.presentation.draft_move.target_symbol == "f_3"
    assert o2.presentation.draft_move.delta < 0

    hist = [HistoryTurn(role="user", content="Tell me about WQCity")]
    o3 = service.respond(
        "What if I improve it?", context=_RIVER_CONTEXT, profile=None, history=hist, focus_solution_index=0
    )
    assert o3.status == "verified" and o3.presentation and o3.presentation.draft_move
    assert o3.presentation.draft_move.target_symbol == "f_1"

    # Genuine choice/preference decision advice must remain blocked.
    for q in ("Should I improve the second objective?", "Which solution should I choose?"):
        refusal = service.respond(q, context=_RIVER_CONTEXT, profile=None, focus_solution_index=0)
        assert refusal.status == "abstained" and refusal.reason == "decision_advice"


def test_override_step_summary_uses_impair_until_when_unclamped_and_impairing() -> None:
    """Unclamped impairing overrides must emit 'Impair until' rather than hardcoded 'Improve until'."""
    from desdeo.api.step_advisor import PartnerProjection, _ObjInfo, _override_step_summary  # noqa: PLC0415

    target = _ObjInfo(
        symbol="f_1",
        name="WQCity",
        maximize=True,
        current=6.20,
        ideal=6.34,
        nadir=4.75,
        value_evidence_id="e1",
    )
    partner = PartnerProjection(
        symbol="f_3",
        name="RFish",
        maximize=True,
        current=5.0,
        delta=0.5,
        estimated=5.5,
        tradeoff_rate=-1.0,
        rho=0.07,
        clamped_level=None,
    )
    lead, _ = _override_step_summary(
        sol_num=1,
        target=target,
        delta_i=-0.5,
        primary=partner,
        ceteris_paribus_names=[],
    )
    assert "Impair until" in lead
    assert "Improve until" not in lead
